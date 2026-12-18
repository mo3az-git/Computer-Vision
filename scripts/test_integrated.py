"""Integrated exam script.

Usage: python scripts/test_integrated.py <images_dir> [output_dir] [--reference-dir <dir>]

For every image it writes, under <output_dir>/<image_id>/:
    prediction.txt  line 1: parent class (Bird/Cat/Dog)
                    line 2: breed, or bird species from the fixed selected route (crop)
                    line 3 (birds only): both routes, "crop: X | segmented: Y"
    mask.png        colorized segmentation mask (black, red, green, blue)
    mask_ids.png    lossless ID mask (0 background, 1 bird, 2 cat, 3 dog)
    detection.jpg   detection visualization (birds only)
and <output_dir>/predictions.csv (every image) and bird_predictions.csv (birds).

For bird images, pass --reference-dir, set BIRD_REFERENCE_DIR, or use the bundled
bird_references/ folder of species-named reference subfolders (species_name/image.jpg).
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

from parent_classifier import predict_parent          # noqa: E402
from segmentation import segment_animal               # noqa: E402
from bird_detection import detect_bird                # noqa: E402
from bird_recognition import recognize_bird, load_policy  # noqa: E402
from pet_recognition import predict_breed             # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
FIELDS = ["image_id", "parent", "prediction", "crop_prediction", "segmented_prediction",
          "selected_route", "detection_found", "foreground_empty", "error"]


def selected_route():
    """Bird route fixed from validation in checkpoints/bird_recognition/policy.json."""
    policy = load_policy()
    return policy.get("selected_route") or policy.get("matching_route", "crop")


def resolve_reference_dir(reference_dir=None):
    """Resolve explicit --reference-dir, BIRD_REFERENCE_DIR, or bundled bird_references/."""
    if reference_dir:
        return str(reference_dir)
    env_dir = os.environ.get("BIRD_REFERENCE_DIR")
    if env_dir:
        return env_dir
    default_dir = ROOT / "bird_references"
    if default_dir.is_dir():
        return str(default_dir)
    return None


def predict_image(image, reference_dir=None):
    """image: RGB uint8 array (H, W, 3). Returns a dict, see keys below."""
    route = selected_route()
    resolved_refs = resolve_reference_dir(reference_dir)
    animal = predict_parent(image)
    mask, foreground = segment_animal(image, animal)
    result = {"parent": animal, "mask": mask, "visualization": None,
              "detection_found": "", "foreground_empty": not bool(foreground.any()),
              "crop_prediction": "", "segmented_prediction": "", "label": "",
              "selected_route": route}
    if animal == "Bird":
        found, _, crop, vis = detect_bird(image)
        result["visualization"] = vis
        result["detection_found"] = bool(found)
        # a missing crop or an empty foreground gives "Unknown"; no fallback for birds
        result["crop_prediction"] = recognize_bird(
            crop if found else None, "crop", reference_dir=resolved_refs
        )
        result["segmented_prediction"] = recognize_bird(
            foreground, "segmented", reference_dir=resolved_refs
        )
        result["label"] = result[f"{route}_prediction"]
    else:
        # documented fallback: an empty predicted foreground uses the full image (flagged in the CSV)
        view = image if result["foreground_empty"] else foreground
        result["label"] = predict_breed(view, animal)
    return result


def image_ids(files):
    ids = [f.stem for f in files]
    return [f.stem if ids.count(f.stem) == 1 else f.name.replace(".", "_") for f in files]


def save(out_dir, image_id, result):
    folder = out_dir / image_id
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(COLORS[result["mask"]]).save(folder / "mask.png")
    Image.fromarray(result["mask"]).save(folder / "mask_ids.png")
    lines = [result["parent"], result["label"]]
    if result["parent"] == "Bird":
        Image.fromarray(result["visualization"]).save(folder / "detection.jpg", quality=95)
        lines.append(f"crop: {result['crop_prediction']} | segmented: {result['segmented_prediction']}")
    (folder / "prediction.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(images_dir, output_dir=None, reference_dir=None):
    out_dir = Path(output_dir) if output_dir else ROOT / "results" / "integrated"
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_refs = resolve_reference_dir(reference_dir)
    files = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in EXTS)
    rows, start = [], time.time()
    for path, image_id in zip(files, image_ids(files)):
        row = dict.fromkeys(FIELDS, "")
        row["image_id"] = image_id
        try:
            with Image.open(path) as im:
                image = np.array(im.convert("RGB"))
            result = predict_image(image, reference_dir=resolved_refs)
            save(out_dir, image_id, result)
            row.update(parent=result["parent"], prediction=result["label"],
                       crop_prediction=result["crop_prediction"],
                       segmented_prediction=result["segmented_prediction"],
                       selected_route=result["selected_route"] if result["parent"] == "Bird" else "",
                       detection_found=result["detection_found"],
                       foreground_empty=result["foreground_empty"])
        except Exception as e:                      # never drop an input silently
            row["error"] = f"{type(e).__name__}: {e}"
            (out_dir / image_id).mkdir(parents=True, exist_ok=True)
            (out_dir / image_id / "prediction.txt").write_text(f"ERROR\n{row['error']}\n", encoding="utf-8")
            print(f"ERROR {path.name}: {row['error']}")
        rows.append(row)

    for name, subset in (("predictions.csv", rows),
                         ("bird_predictions.csv", [r for r in rows if r["parent"] == "Bird"])):
        with (out_dir / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(subset)
    failed = sum(bool(r["error"]) for r in rows)
    print(f"{len(files)} images, {failed} failed, {time.time() - start:.1f}s -> {out_dir}")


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
