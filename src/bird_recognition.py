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
PROTOTYPE_FILES = {
    "crop": CHECKPOINTS / "bird_recognition" / "prototypes_crop.npz",
    "segmented": CHECKPOINTS / "bird_recognition" / "prototypes_segmented.npz",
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


def match_prepared_anchor_detailed(anchor_rgb, candidates, route=None):
    """Match prepared views and return full cosine similarity & threshold diagnostics."""

    if route is None:
        route = load_policy()["matching_route"]

    num_candidates = len(candidates)
    base_diag = {
        "route": route,
        "anchor_valid": False,
        "num_candidates": num_candidates,
        "num_valid_candidates": 0,
        "valid_indices": [],
        "best_index": None,
        "best_score": None,
        "threshold": None,
        "accepted": False,
        "decision": "No match",
        "scores": {},
        "reason": "",
    }

    if not valid_view(anchor_rgb):
        base_diag["reason"] = "Invalid or empty anchor view"
        return base_diag

    base_diag["anchor_valid"] = True
    valid_indices = [idx for idx, view in enumerate(candidates) if valid_view(view)]
    base_diag["valid_indices"] = valid_indices
    base_diag["num_valid_candidates"] = len(valid_indices)

    if not valid_indices:
        base_diag["reason"] = "No valid candidate views"
        return base_diag

    prepared_views = [anchor_rgb] + [candidates[idx] for idx in valid_indices]
    embeddings = encode_views(prepared_views, route)
    anchor_emb = embeddings[0]
    if not np.isfinite(anchor_emb).all():
        base_diag["reason"] = "Non-finite anchor embedding"
        return base_diag

    cand_embs = embeddings[1:]
    raw_scores = cand_embs @ anchor_emb
    scores_map = {}
    finite_mask = np.isfinite(raw_scores)
    for idx, score, ok in zip(valid_indices, raw_scores.tolist(), finite_mask.tolist()):
        scores_map[idx] = float(score) if ok else None
    base_diag["scores"] = scores_map

    if not finite_mask.any():
        base_diag["reason"] = "Non-finite similarity scores"
        return base_diag

    safe_scores = np.where(finite_mask, raw_scores, -np.inf)
    best_pos = int(safe_scores.argmax())
    best_index = valid_indices[best_pos]
    best_score = float(raw_scores[best_pos])
    threshold = anchor_threshold(len(valid_indices), route)

    accepted = bool(best_score >= threshold)
    base_diag["best_index"] = best_index
    base_diag["best_score"] = best_score
    base_diag["threshold"] = threshold
    base_diag["accepted"] = accepted
    base_diag["decision"] = best_index if accepted else "No match"
    base_diag["reason"] = (
        "Accepted match above threshold" if accepted else "Best candidate below threshold"
    )
    return base_diag


def match_prepared_anchor(anchor_rgb, candidates, route=None):
    """Match prepared views, preserving original candidate indices."""
    return match_prepared_anchor_detailed(anchor_rgb, candidates, route)["decision"]


def match_anchor_detailed(anchor_rgb, candidates):
    """Run predicted-view preparation on anchor & candidates and return full match diagnostics."""

    route = load_policy()["matching_route"]
    try:
        anchor_view = prepare_view(anchor_rgb, route)
    except ValueError:
        anchor_view = None

    candidate_views = []
    for image in candidates:
        try:
            candidate_views.append(prepare_view(image, route))
        except ValueError:
            candidate_views.append(None)

    return match_prepared_anchor_detailed(anchor_view, candidate_views, route)


def match_anchor(anchor_rgb, candidates):
    """Accept original RGB images; apply the selected predicted-view route consistently."""
    return match_anchor_detailed(anchor_rgb, candidates)["decision"]

# endregion

# region named reference recognition


@lru_cache(maxsize=2)
def load_stored_prototypes(route):
    """Load precomputed 195-species deployment prototypes for the given recognition route."""

    if route not in ROUTES:
        raise ValueError("route must be crop or segmented")

    proto_path = PROTOTYPE_FILES[route]
    if not proto_path.is_file():
        raise FileNotFoundError(
            f"Stored bird prototype file missing for {route} route: {proto_path}. "
            "Run `python training/build_bird_prototypes.py` to regenerate it."
        )

    policy = load_policy()
    expected_dim = int(policy["embedding_size"])

    with np.load(proto_path, allow_pickle=False) as archive:
        if "prototypes" not in archive or "species" not in archive:
            raise ValueError(f"Malformed prototype archive (missing arrays): {proto_path}")
        prototypes = np.asarray(archive["prototypes"], dtype=np.float32)
        species = [str(label) for label in archive["species"].tolist()]

    if prototypes.ndim != 2 or prototypes.shape[1] != expected_dim:
        raise ValueError(
            f"Invalid prototype matrix shape {prototypes.shape} in {proto_path} "
            f"(expected (N, {expected_dim}))"
        )
    if len(species) == 0 or len(species) != prototypes.shape[0]:
        raise ValueError(f"Species label count mismatch in {proto_path}")
    if not np.isfinite(prototypes).all():
        raise ValueError(f"Non-finite values in prototype archive {proto_path}")

    return prototypes, species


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
    """Name a bird species from stored 195-species prototypes or an optional custom folder."""

    if route not in ROUTES:
        raise ValueError("route must be crop or segmented")

    if not valid_view(view_rgb):
        return "Unknown"

    if reference_dir is not None:
        directory = reference_dir
    else:
        directory = os.environ.get("BIRD_REFERENCE_DIR")

    if directory:
        resolved_dir = str(Path(directory).resolve())
        prototypes, species = reference_prototypes(resolved_dir, route)
    else:
        prototypes, species = load_stored_prototypes(route)

    query_embedding = encode_views([view_rgb], route)[0]
    if not np.isfinite(query_embedding).all():
        return "Unknown"

    scores = prototypes @ query_embedding

    if not np.isfinite(scores).any():
        return "Unknown"

    scores = np.where(np.isfinite(scores), scores, -np.inf)
    best_index = int(scores.argmax())

    if threshold is not None and scores[best_index] < threshold:
        return "Unknown"

    return species[best_index]

# endregion
