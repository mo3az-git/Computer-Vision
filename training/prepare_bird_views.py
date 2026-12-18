# region imports and configuration

"""Prepare cached 320x320 predicted bird views for crop and segmented recognition training/evaluation.

Mirrors notebooks/bird_recognition/01-prepare-bird-views.ipynb using the team's trained
YOLOv8n bird detector (member 3) and ResNet34 U-Net segmentation model (member 2).

Example:
    python training/prepare_bird_views.py --output-dir prepared_bird_views
    python training/prepare_bird_views.py --smoke 20 --output-dir runs/smoke_bird_views
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.bird_detection import detect_bird, load_model as load_detector  # noqa: E402
from src.segmentation import segment_animal, load_model as load_segmenter  # noqa: E402

# endregion

# region view preparation helpers


def load_image(dataset_root, image_path):

    with Image.open(dataset_root / image_path) as image:
        return np.array(image.convert("RGB"))


def prepare_bird_view(image_rgb, route):

    if route == "crop":
        found, _, crop_rgb, _ = detect_bird(image_rgb)

        if not found or crop_rgb is None or crop_rgb.size == 0:
            return None, "missing_detection"

        return crop_rgb, None

    elif route == "segmented":
        class_mask, foreground_rgb = segment_animal(image_rgb, "Birds")

        if not np.any(class_mask == 1):
            return None, "empty_foreground"

        return foreground_rgb, None

    else:
        raise ValueError(f"Invalid route: {route}")


def cache_bird_views(rows, route, dataset_root, output_root, image_size):

    route_path = output_root / route
    route_path.mkdir(parents=True, exist_ok=True)

    records = []
    start = time.perf_counter()

    for row in rows.to_dict("records"):
        image_rgb = load_image(dataset_root, row["image_path"])
        view, error = prepare_bird_view(image_rgb, route)

        record = dict(row)
        record["view_path"] = ""
        record["view_valid"] = view is not None
        record["failure_reason"] = error or ""

        if view is not None:
            relative_path = Path(row["image_path"])
            relative_path = relative_path.with_suffix(relative_path.suffix + ".png")

            save_path = route_path / relative_path
            save_path.parent.mkdir(parents=True, exist_ok=True)

            resized = Image.fromarray(view).resize(
                (image_size, image_size),
                Image.Resampling.BILINEAR
            )
            resized.save(save_path)

            record["view_path"] = save_path.relative_to(output_root).as_posix()

        records.append(record)

    manifest = pd.DataFrame(records)
    manifest.to_csv(route_path / "manifest.csv", index=False)

    elapsed = time.perf_counter() - start
    successful = int(manifest["view_valid"].sum())
    failed = int((~manifest["view_valid"]).sum())
    coverage = float(manifest["view_valid"].mean())

    print(
        f"[{route}] total={len(manifest)} valid={successful} "
        f"failed={failed} coverage={coverage:.2%} elapsed={elapsed:.2f}s"
    )

    return manifest

# endregion

# region main entry point


def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset-root",
        default=str(ROOT / "CVDatasetFall26")
    )
    parser.add_argument(
        "--splits-dir",
        default=str(ROOT / "splits")
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "prepared_bird_views")
    )
    parser.add_argument(
        "--routes",
        nargs="+",
        default=["crop", "segmented"],
        choices=["crop", "segmented"]
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=320
    )
    parser.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="if > 0, sample N base/train rows only"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="device string for segmentation model (e.g. cuda or cpu)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    splits_dir = Path(args.splits_dir)
    output_dir = Path(args.output_dir)

    images = pd.read_csv(splits_dir / "images.csv")
    species = pd.read_csv(splits_dir / "bird_species.csv")

    birds = images[images["parent_class"] == "Birds"].copy()
    birds = birds.merge(
        species,
        on="subclass",
        how="left",
        validate="many_to_one"
    )

    assert birds["species_split"].notna().all(), "Missing species_split labels"

    if args.smoke > 0:
        base_train = birds[
            (birds["species_split"] == "base")
            & (birds["split"] == "train")
        ]
        birds = base_train.sample(args.smoke, random_state=args.seed)

    if "crop" in args.routes:
        load_detector()

    if "segmented" in args.routes:
        load_segmenter(device=args.device)

    for route in args.routes:
        cache_bird_views(
            birds,
            route,
            dataset_root,
            output_dir,
            args.image_size
        )


if __name__ == "__main__":
    main()

# endregion
