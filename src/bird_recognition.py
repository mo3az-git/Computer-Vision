"""Bird recognition on prepared RGB views; anchor matching on original RGB images."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

try:
    from .bird_model import SiameseNetwork
except ImportError:
    from bird_model import SiameseNetwork

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "checkpoints"
ROUTE_FOLDERS = {"crop": "bird_crop", "segmented": "bird_masked"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_policy():
    with (CHECKPOINTS / "bird_recognition" / "policy.json").open() as f:
        return json.load(f)


@lru_cache(maxsize=2)
def load_route(route):
    policy = load_policy()
    folder = CHECKPOINTS / ROUTE_FOLDERS[route]
    model = SiameseNetwork(policy["embedding_size"]).to(DEVICE)
    model.load_state_dict(torch.load(folder / "best_model.pth", map_location=DEVICE, weights_only=True))
    model.eval()
    with np.load(folder / "support_gallery.npz", allow_pickle=False) as data:
        prototypes = data["prototypes"]
        species = data["species"]
    transform = transforms.Compose([
        transforms.Resize((policy["image_size"], policy["image_size"])),
        transforms.ToTensor(), transforms.Normalize(policy["mean"], policy["std"])
    ])
    return model, prototypes, species, transform


def valid_view(view):
    if view is None:
        return False
    if not isinstance(view, np.ndarray) or view.dtype != np.uint8 or view.ndim != 3 or view.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 NumPy array of shape H x W x 3.")
    return view.size > 0 and bool(np.any(view))


@torch.no_grad()
def encode_views(views, route):
    model, _, _, transform = load_route(route)
    result = []
    for start in range(0, len(views), 64):
        images = torch.stack([transform(Image.fromarray(v)) for v in views[start:start+64]]).to(DEVICE)
        result.append(model(images).cpu().numpy())
    return np.concatenate(result, axis=0)


def recognize_bird(view_rgb, route):
    """Return a base species label or Unknown. Input is the already prepared crop or foreground."""
    if route not in ROUTE_FOLDERS:
        raise ValueError("route must be crop or segmented")
    if not valid_view(view_rgb):
        return "Unknown"
    _, prototypes, species, _ = load_route(route)
    scores = prototypes @ encode_views([view_rgb], route)[0]
    if not np.isfinite(scores).any():
        return "Unknown"
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    i = int(scores.argmax())
    return str(species[i]) if scores[i] >= load_policy()["recognition_thresholds"][route] else "Unknown"


def match_prepared_anchor(anchor_rgb, candidates):
    """Match prepared views, preserving original candidate indices."""
    if not valid_view(anchor_rgb):
        return "No match"
    valid = [i for i, v in enumerate(candidates) if valid_view(v)]
    if not valid:
        return "No match"
    policy = load_policy()
    embeddings = encode_views([anchor_rgb] + [candidates[i] for i in valid], policy["matching_route"])
    scores = embeddings[1:] @ embeddings[0]
    if not np.isfinite(scores).any():
        return "No match"
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    i = int(scores.argmax())
    return valid[i] if scores[i] >= policy["no_match_threshold"] else "No match"


def prepare_view(image_rgb, route):
    if not valid_view(image_rgb):
        return None
    if route == "segmented":
        try:
            from .segmentation import segment_animal
        except ImportError:
            from segmentation import segment_animal
        mask, foreground = segment_animal(image_rgb, "Bird")
        return foreground if np.any(mask == 1) and valid_view(foreground) else None
    try:
        from .bird_detection import detect_bird
    except ImportError:
        from bird_detection import detect_bird
    found, _, crop, _ = detect_bird(image_rgb)
    return crop if found and valid_view(crop) else None


def match_anchor(anchor_rgb, candidates):
    """Accept original RGB images; apply the selected predicted-view route consistently."""
    route = load_policy()["matching_route"]
    anchor = prepare_view(anchor_rgb, route)
    if anchor is None:
        return "No match"
    views = [prepare_view(image, route) for image in candidates]
    return match_prepared_anchor(anchor, views)
