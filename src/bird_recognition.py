# region imports and configuration

"""Final bird embeddings, named reference recognition and individual anchor matching."""

import json
import os
import warnings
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

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
POLICY_PATH = CHECKPOINTS / "bird_recognition" / "policy.json"
ROUTE_FOLDERS = {
    "crop": "bird_crop",
    "segmented": "bird_masked",
}
ROUTES = ("crop", "segmented")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# endregion

# region policy and model loading


@lru_cache(maxsize=1)
def load_policy():

    with POLICY_PATH.open(encoding="utf-8") as file:
        policy = json.load(file)

    policy.setdefault("matching_route", policy["selected_route"])

    return policy


@lru_cache(maxsize=2)
def load_route(route):

    if route not in ROUTES:
        raise ValueError("route must be crop or segmented")

    policy = load_policy()
    folder = CHECKPOINTS / ROUTE_FOLDERS[route]

    model = SiameseNetwork(policy["embedding_size"]).to(DEVICE)

    state_dict = torch.load(
        folder / "best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((policy["image_size"], policy["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(policy["mean"], policy["std"]),
    ])

    return model, transform

# endregion

# region view validation and preprocessing


def valid_view(view):

    if view is None:
        return False

    if (
        not isinstance(view, np.ndarray)
        or view.dtype != np.uint8
        or view.ndim != 3
        or view.shape[2] != 3
    ):
        raise ValueError("Expected an RGB uint8 NumPy array of shape H x W x 3.")

    return view.size > 0 and bool(np.any(view))


@torch.inference_mode()
def encode_views(views, route):

    model, transform = load_route(route)

    if not views:
        embedding_size = load_policy()["embedding_size"]
        return np.empty((0, embedding_size), dtype=np.float32)

    batches = []

    for start in range(0, len(views), 64):
        chunk = views[start:start + 64]
        tensors = []

        for view in chunk:
            pil_image = Image.fromarray(view)
            tensors.append(transform(pil_image))

        batch = torch.stack(tensors).to(DEVICE)
        batches.append(model(batch).cpu().numpy())

    return np.concatenate(batches, axis=0)


def prepare_view(image_rgb, route):

    if not valid_view(image_rgb):
        return None

    if route == "segmented":
        try:
            from .segmentation import segment_animal
        except ImportError:
            from segmentation import segment_animal

        mask, foreground = segment_animal(image_rgb, "Bird")

        if np.any(mask == 1) and valid_view(foreground):
            return foreground

        return None

    if route == "crop":
        try:
            from .bird_detection import detect_bird
        except ImportError:
            from bird_detection import detect_bird

        found, _, crop, _ = detect_bird(image_rgb)

        if found and valid_view(crop):
            return crop

        return None

    raise ValueError("route must be crop or segmented")

# endregion

# region anchor matching


def anchor_threshold(n, route):

    if n < 1:
        raise ValueError("At least one candidate is needed")

    policy = load_policy()
    points = policy["thresholds"][route]["anchor"]
    criterion = policy["criterion"]

    counts = sorted(int(key) for key in points)
    values = []

    for count in counts:
        values.append(points[str(count)][criterion])

    if n not in counts:
        warnings.warn(
            f"{n} valid references: interpolated/clamped threshold; not independently calibrated",
            RuntimeWarning,
            stacklevel=2,
        )

    return float(np.interp(n, counts, values))


def match_prepared_anchor(anchor_rgb, candidates, route=None):
    """Match prepared views, preserving original candidate indices."""

    if route is None:
        route = load_policy()["matching_route"]

    if not valid_view(anchor_rgb):
        return "No match"

    valid_indices = []

    for index, view in enumerate(candidates):
        if valid_view(view):
            valid_indices.append(index)

    if not valid_indices:
        return "No match"

    prepared_views = [anchor_rgb]

    for index in valid_indices:
        prepared_views.append(candidates[index])

    embeddings = encode_views(prepared_views, route)
    scores = embeddings[1:] @ embeddings[0]

    if not np.isfinite(scores).any():
        return "No match"

    scores = np.where(np.isfinite(scores), scores, -np.inf)
    best = int(scores.argmax())
    threshold = anchor_threshold(len(valid_indices), route)

    if scores[best] >= threshold:
        return valid_indices[best]

    return "No match"


def match_anchor(anchor_rgb, candidates):
    """Accept original RGB images; apply the selected predicted-view route consistently."""

    route = load_policy()["matching_route"]
    anchor_view = prepare_view(anchor_rgb, route)

    if anchor_view is None:
        return "No match"

    candidate_views = []

    for image in candidates:
        candidate_views.append(prepare_view(image, route))

    return match_prepared_anchor(anchor_view, candidate_views, route)

# endregion

# region named reference recognition


@lru_cache(maxsize=4)
def reference_prototypes(folder, route):

    root = Path(folder)

    if not root.is_dir():
        raise FileNotFoundError(f"Labeled bird reference directory missing: {root}")

    labels = []
    vectors = []

    species_dirs = sorted(
        path for path in root.iterdir()
        if path.is_dir()
    )

    for species_dir in species_dirs:
        views = []

        image_files = sorted(
            path for path in species_dir.iterdir()
            if path.is_file() and path.suffix.lower() in EXTS
        )

        for path in image_files:
            with Image.open(path) as image:
                image_rgb = np.array(image.convert("RGB"))

            view = prepare_view(image_rgb, route)

            if valid_view(view):
                views.append(view)

        if views:
            mean_embedding = encode_views(views, route).mean(axis=0)
            norm = np.linalg.norm(mean_embedding)

            if np.isfinite(norm) and norm > 0:
                labels.append(species_dir.name)
                vectors.append(mean_embedding / norm)

    if not vectors:
        raise ValueError(f"No valid labeled references for {route}: {root}")

    return np.stack(vectors), labels


def recognize_bird(view_rgb, route, reference_dir=None, threshold=None):
    """Name a subclass using labeled references. Closed-set unless an explicitly calibrated threshold is supplied."""

    if route not in ROUTES:
        raise ValueError("route must be crop or segmented")

    if not valid_view(view_rgb):
        return "Unknown"

    if reference_dir is not None:
        directory = reference_dir
    else:
        directory = os.environ.get("BIRD_REFERENCE_DIR")

    if not directory:
        raise ValueError(
            "Named bird recognition requires BIRD_REFERENCE_DIR with species-labeled image folders"
        )

    resolved_dir = str(Path(directory).resolve())
    prototypes, species = reference_prototypes(resolved_dir, route)
    query_embedding = encode_views([view_rgb], route)[0]
    scores = prototypes @ query_embedding

    if not np.isfinite(scores).any():
        return "Unknown"

    scores = np.where(np.isfinite(scores), scores, -np.inf)
    best_index = int(scores.argmax())

    if threshold is not None and scores[best_index] < threshold:
        return "Unknown"

    return species[best_index]

# endregion
