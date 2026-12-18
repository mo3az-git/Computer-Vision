"""Integrated exam script (Exam 1).

Usage:
    python scripts/test_integrated.py <images_dir> [output_dir] [--reference-dir <dir>]

For every image it writes, under <output_dir>/<image_id>/:
    <image_id>.txt    line 1: parent class (Bird / Cat / Dog)
                      line 2: both subclass predictions separated by ", "
                              Bird:    <crop_prediction>, <segmented_prediction>
                              Cat/Dog: <original_prediction>, <segmented_prediction>
    segmentation.png  predicted 4-class segmentation mask (black, red bird, green cat, blue dog)
    detection.jpg     predicted bounding-box visualization (birds only)

It also exports <output_dir>/predictions.csv (all images) and bird_predictions.csv (birds).
By default, birds are recognized against the stored 195-species deployment prototypes
in checkpoints/bird_recognition/prototypes_{crop,segmented}.npz. Pass --reference-dir
or set BIRD_REFERENCE_DIR only to override with a custom labeled folder.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parent_classifier import predict_parent            # noqa: E402
from segmentation import segment_animal                 # noqa: E402
from bird_detection import detect_bird                  # noqa: E402
from bird_recognition import recognize_bird, load_policy  # noqa: E402
from pet_recognition import predict_pet_breeds          # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
FIELDS = [
    "image_id",
    "filename",
    "parent",
    "prediction_1",
    "prediction_2",
    "crop_prediction",
    "original_prediction",
    "segmented_prediction",
    "detection_found",
    "foreground_empty",
    "segmented_fallback_used",
    "error",
]


def selected_route():
    """Bird primary route recorded in checkpoints/bird_recognition/policy.json."""
    policy = load_policy()
    return policy.get("selected_route") or policy.get("matching_route", "crop")


def resolve_reference_dir(reference_dir=None):
    """Return explicit --reference-dir or BIRD_REFERENCE_DIR; None uses default 195-species prototypes."""
    if reference_dir:
        return str(reference_dir)
    env_dir = os.environ.get("BIRD_REFERENCE_DIR")
    if env_dir:
        return env_dir
    return None


def predict_image(image, reference_dir=None):
    """image: RGB uint8 array (H, W, 3). Returns prediction dict."""
    route = selected_route()
    resolved_refs = resolve_reference_dir(reference_dir)
    animal = predict_parent(image)
    mask, foreground = segment_animal(image, animal)
    fg_empty = foreground is None or foreground.size == 0 or not bool(foreground.any())
    result = {
        "parent": animal,
        "mask": mask,
        "visualization": None,
        "detection_found": "",
        "foreground_empty": fg_empty,
        "segmented_fallback_used": False,
        "crop_prediction": "",
        "original_prediction": "",
        "segmented_prediction": "",
        "prediction_1": "",
        "prediction_2": "",
        "label": "",
        "selected_route": route,
    }
    if animal == "Bird":
        found, _, crop, vis = detect_bird(image)
        result["visualization"] = vis
        result["detection_found"] = bool(found)
        # Missing crop or empty foreground gives "Unknown"; no fallback for birds.
        crop_pred = recognize_bird(
            crop if found else None, "crop", reference_dir=resolved_refs
        )
        seg_pred = recognize_bird(
            foreground if not fg_empty else None, "segmented", reference_dir=resolved_refs
        )
        result["crop_prediction"] = crop_pred
        result["segmented_prediction"] = seg_pred
        result["prediction_1"] = crop_pred
        result["prediction_2"] = seg_pred
        result["label"] = result[f"{route}_prediction"]
    else:
        pet_preds = predict_pet_breeds(image, foreground, animal)
        result["original_prediction"] = pet_preds["original_prediction"]
        result["segmented_prediction"] = pet_preds["segmented_prediction"]
        result["foreground_empty"] = pet_preds["foreground_empty"]
        result["segmented_fallback_used"] = pet_preds["segmented_fallback_used"]
        result["prediction_1"] = pet_preds["original_prediction"]
        result["prediction_2"] = pet_preds["segmented_prediction"]
        result["label"] = pet_preds["segmented_prediction"]
    return result


def image_ids(files):
    """Derive collision-free folder/text IDs dynamically from input filenames."""
    stem_counts = {}
    for f in files:
        key = f.stem.lower()
        stem_counts[key] = stem_counts.get(key, 0) + 1

    used = set()
    resolved = []
    for f in files:
        base = f.stem if stem_counts[f.stem.lower()] == 1 else f.name.replace(".", "_")
        candidate = base
        suffix = 2
        while candidate.lower() in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate.lower())
        resolved.append(candidate)
    return resolved


def save(out_dir, image_id, result):
    folder = out_dir / image_id
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(COLORS[result["mask"]]).save(folder / "segmentation.png")
    if result["parent"] == "Bird" and result["visualization"] is not None:
        Image.fromarray(result["visualization"]).save(folder / "detection.jpg", quality=95)
    lines = [
        result["parent"],
        f"{result['prediction_1']}, {result['prediction_2']}",
    ]
    (folder / f"{image_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(images_dir, output_dir=None, reference_dir=None):
    in_dir = Path(images_dir)
    if not in_dir.is_dir():
        print(f"ERROR: Input images directory does not exist: {in_dir}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(output_dir) if output_dir else ROOT / "results" / "integrated"
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_refs = resolve_reference_dir(reference_dir)
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        print(f"ERROR: No supported images found in {in_dir}", file=sys.stderr)
        sys.exit(1)

    rows, start = [], time.time()
    for path, image_id in zip(files, image_ids(files)):
        row = dict.fromkeys(FIELDS, "")
        row["image_id"] = image_id
        row["filename"] = path.name
        try:
            with Image.open(path) as im:
                image = np.array(im.convert("RGB"))
            result = predict_image(image, reference_dir=resolved_refs)
            save(out_dir, image_id, result)
            row.update(
                parent=result["parent"],
                prediction_1=result["prediction_1"],
                prediction_2=result["prediction_2"],
                crop_prediction=result["crop_prediction"],
                original_prediction=result["original_prediction"],
                segmented_prediction=result["segmented_prediction"],
                detection_found=result["detection_found"],
                foreground_empty=result["foreground_empty"],
                segmented_fallback_used=result["segmented_fallback_used"],
            )
        except Exception as e:                      # never drop an input silently
            row["error"] = f"{type(e).__name__}: {e}"
            (out_dir / image_id).mkdir(parents=True, exist_ok=True)
            (out_dir / image_id / f"{image_id}.txt").write_text(
                f"ERROR\n{row['error']}\n", encoding="utf-8"
            )
            print(f"ERROR {path.name}: {row['error']}", file=sys.stderr)
        rows.append(row)

    for name, subset in (
        ("predictions.csv", rows),
        ("bird_predictions.csv", [r for r in rows if r["parent"] == "Bird"]),
    ):
        with (out_dir / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(subset)
    failed = sum(bool(r["error"]) for r in rows)
    print(f"{len(files)} images, {failed} failed, {time.time() - start:.1f}s -> {out_dir}")
    if failed > 0:
        sys.exit(1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("images_dir")
    parser.add_argument("output_dir", nargs="?", default=None)
    parser.add_argument(
        "--reference-dir",
        default=None,
        help="directory of species-named bird reference folders (overrides BIRD_REFERENCE_DIR)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    args = parse_args()
    main(args.images_dir, args.output_dir, reference_dir=args.reference_dir)
