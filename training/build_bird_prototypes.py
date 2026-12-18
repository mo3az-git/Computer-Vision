"""Build compact 195-species deployment support prototypes for both bird recognition routes.

Selects five distinct, paired valid support images per species from the original dataset
(excluding bundled sample/test inputs by filename and SHA-256 hash), extracts predicted
crops (Member 3 detector) and predicted RGB foregrounds on black (Member 2 segmenter),
encodes them with the respective trained Siamese ResNet18 checkpoints, averages each
species' five embeddings, L2-normalizes the resulting prototypes, validates all invariants,
and saves portable `.npz` prototype matrices plus `support_manifest.csv` and
`support_metadata.json` under `checkpoints/bird_recognition/`.

Usage:
    python training/build_bird_prototypes.py
"""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bird_detection import detect_bird                          # noqa: E402
from bird_recognition import encode_views, load_policy, valid_view  # noqa: E402
from segmentation import segment_animal                       # noqa: E402

SAMPLE_DIRS = ("test_images", "anchor_images")
SAMPLE_FILES = ("anchor.jpg",)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_excluded_samples(root: Path):
    """Collect basenames and SHA-256 digests of bundled sample/smoke-test images."""
    excluded_names = set()
    excluded_hashes = set()
    for rel_dir in SAMPLE_DIRS:
        folder = root / rel_dir
        if folder.is_dir():
            for p in folder.iterdir():
                if p.is_file() and p.suffix.lower() in EXTS:
                    excluded_names.add(p.name.lower())
                    excluded_hashes.add(sha256_file(p))
    for rel_file in SAMPLE_FILES:
        p = root / rel_file
        if p.is_file():
            excluded_names.add(p.name.lower())
            excluded_hashes.add(sha256_file(p))
    return excluded_names, excluded_hashes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset-root", default=str(ROOT / "CVDatasetFall26"))
    parser.add_argument("--splits-dir", default=str(ROOT / "splits"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "checkpoints" / "bird_recognition"),
    )
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    start_time = time.time()

    dataset_root = Path(args.dataset_root)
    splits_dir = Path(args.splits_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.shots < 1:
        raise ValueError("--shots must be at least 1")

    policy = load_policy()
    image_size = int(policy["image_size"])
    embedding_size = int(policy["embedding_size"])
    checkpoint_epochs = policy["checkpoint_epochs"]

    with (splits_dir / "bird_species.csv").open(encoding="utf-8") as f:
        species_split_map = {
            row["subclass"]: row["species_split"]
            for row in csv.DictReader(f)
        }

    with (splits_dir / "images.csv").open(encoding="utf-8") as f:
        rows_by_species = defaultdict(list)
        for row in csv.DictReader(f):
            if row["parent_class"] == "Birds":
                rows_by_species[row["subclass"]].append(row)

    all_species = sorted(species_split_map.keys())
    if len(all_species) != 195:
        raise RuntimeError(
            f"Expected 195 species in bird_species.csv, found {len(all_species)}"
        )

    excluded_names, excluded_hashes = collect_excluded_samples(ROOT)
    excluded_records = []
    rng = random.Random(args.seed)

    crop_prototypes = []
    seg_prototypes = []
    manifest_rows = []
    insufficient = []
    used_paths = set()

    print(
        f"Building {args.shots}-shot paired support prototypes for "
        f"{len(all_species)} species (seed={args.seed})..."
    )

    for idx, species in enumerate(all_species, 1):
        candidates = list(rows_by_species.get(species, []))
        rng.shuffle(candidates)

        chosen_crop_views = []
        chosen_seg_views = []
        chosen_meta = []

        for row in candidates:
            rel_path = row["image_path"]
            if rel_path in used_paths:
                continue

            full_path = dataset_root / rel_path
            if not full_path.is_file():
                continue

            if full_path.name.lower() in excluded_names:
                excluded_records.append(
                    {"image_path": rel_path, "reason": "sample_filename"}
                )
                continue

            if sha256_file(full_path) in excluded_hashes:
                excluded_records.append(
                    {"image_path": rel_path, "reason": "sample_sha256"}
                )
                continue

            try:
                with Image.open(full_path) as im:
                    image_rgb = np.array(im.convert("RGB"))
            except Exception:
                continue

            if not valid_view(image_rgb):
                continue

            found, _, crop_rgb, _ = detect_bird(image_rgb)
            if not (found and valid_view(crop_rgb)):
                continue

            mask, seg_rgb = segment_animal(image_rgb, "Bird")
            if not (np.any(mask == 1) and valid_view(seg_rgb)):
                continue

            chosen_crop_views.append(crop_rgb)
            chosen_seg_views.append(seg_rgb)
            chosen_meta.append(row)
            used_paths.add(rel_path)

            if len(chosen_meta) == args.shots:
                break

        if len(chosen_meta) < args.shots:
            insufficient.append((species, len(chosen_meta)))
            continue

        crop_embs = encode_views(chosen_crop_views, "crop")
        seg_embs = encode_views(chosen_seg_views, "segmented")

        if crop_embs.shape != (args.shots, embedding_size) or not np.isfinite(crop_embs).all():
            raise RuntimeError(f"Invalid crop embeddings computed for {species}")
        if seg_embs.shape != (args.shots, embedding_size) or not np.isfinite(seg_embs).all():
            raise RuntimeError(f"Invalid segmented embeddings computed for {species}")

        crop_mean = crop_embs.mean(axis=0)
        crop_norm = np.linalg.norm(crop_mean)
        if not np.isfinite(crop_norm) or crop_norm <= 0:
            raise RuntimeError(f"Zero/non-finite mean norm for crop route: {species}")
        crop_prototypes.append((crop_mean / crop_norm).astype(np.float32))

        seg_mean = seg_embs.mean(axis=0)
        seg_norm = np.linalg.norm(seg_mean)
        if not np.isfinite(seg_norm) or seg_norm <= 0:
            raise RuntimeError(f"Zero/non-finite mean norm for segmented route: {species}")
        seg_prototypes.append((seg_mean / seg_norm).astype(np.float32))

        for shot_idx, row in enumerate(chosen_meta, 1):
            manifest_rows.append({
                "species": species,
                "species_split": species_split_map[species],
                "shot_index": shot_idx,
                "image_path": row["image_path"],
                "split": row["split"],
                "crop_valid": 1,
                "segmented_valid": 1,
                "seed": args.seed,
            })

        if idx % 25 == 0 or idx == len(all_species):
            print(f"  {idx}/{len(all_species)} species processed ({time.time() - start_time:.1f}s)")

    if insufficient:
        details = ", ".join(f"{s} ({c}/{args.shots})" for s, c in insufficient)
        raise RuntimeError(f"Insufficient valid paired support images: {details}")

    crop_matrix = np.stack(crop_prototypes, axis=0).astype(np.float32)
    seg_matrix = np.stack(seg_prototypes, axis=0).astype(np.float32)
    species_arr = np.array(all_species, dtype="<U64")
    support_counts = np.full(len(all_species), args.shots, dtype=np.int32)

    # Strict validation checks
    for name, mat in (("crop", crop_matrix), ("segmented", seg_matrix)):
        if mat.shape != (len(all_species), embedding_size):
            raise RuntimeError(f"{name} prototype shape mismatch: {mat.shape}")
        if not np.isfinite(mat).all():
            raise RuntimeError(f"{name} prototypes contain non-finite values")
        norms = np.linalg.norm(mat, axis=1)
        if np.max(np.abs(norms - 1.0)) > 1e-5:
            raise RuntimeError(f"{name} prototypes are not unit length: min={norms.min()}, max={norms.max()}")

    if len(set(r["image_path"] for r in manifest_rows)) != len(all_species) * args.shots:
        raise RuntimeError("Duplicate support image path detected across manifest rows")

    crop_npz = output_dir / "prototypes_crop.npz"
    seg_npz = output_dir / "prototypes_segmented.npz"
    manifest_csv = output_dir / "support_manifest.csv"
    metadata_json = output_dir / "support_metadata.json"

    np.savez_compressed(
        crop_npz,
        prototypes=crop_matrix,
        species=species_arr,
        support_counts=support_counts,
        route=np.array("crop"),
        seed=np.array(args.seed, dtype=np.int32),
        shots_per_species=np.array(args.shots, dtype=np.int32),
        image_size=np.array(image_size, dtype=np.int32),
        embedding_size=np.array(embedding_size, dtype=np.int32),
        checkpoint_epoch=np.array(int(checkpoint_epochs["crop"]), dtype=np.int32),
    )

    np.savez_compressed(
        seg_npz,
        prototypes=seg_matrix,
        species=species_arr,
        support_counts=support_counts,
        route=np.array("segmented"),
        seed=np.array(args.seed, dtype=np.int32),
        shots_per_species=np.array(args.shots, dtype=np.int32),
        image_size=np.array(image_size, dtype=np.int32),
        embedding_size=np.array(embedding_size, dtype=np.int32),
        checkpoint_epoch=np.array(int(checkpoint_epochs["segmented"]), dtype=np.int32),
    )

    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "species", "species_split", "shot_index", "image_path",
                "split", "crop_valid", "segmented_valid", "seed",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    crop_norms = np.linalg.norm(crop_matrix, axis=1)
    seg_norms = np.linalg.norm(seg_matrix, axis=1)
    metadata = {
        "purpose": "Deployment 195-species support prototypes for closed-set Integrated Test inference",
        "selection_procedure": (
            "Sorted species order; per-species rows shuffled with random.Random(seed); "
            "first K distinct images passing both YOLOv8n bird detection (crop) and "
            "ResNet34-UNet bird foreground extraction (segmented), excluding bundled sample inputs."
        ),
        "seed": args.seed,
        "shots_per_species": args.shots,
        "species_count": len(all_species),
        "total_support_images": len(manifest_rows),
        "identical_species_and_support_across_routes": True,
        "embedding_size": embedding_size,
        "image_size": image_size,
        "checkpoint_epochs": checkpoint_epochs,
        "excluded_samples": excluded_records,
        "validation": {
            "crop": {
                "shape": list(crop_matrix.shape),
                "dtype": str(crop_matrix.dtype),
                "all_finite": bool(np.isfinite(crop_matrix).all()),
                "norm_min": float(crop_norms.min()),
                "norm_max": float(crop_norms.max()),
                "file": crop_npz.name,
                "size_bytes": crop_npz.stat().st_size,
            },
            "segmented": {
                "shape": list(seg_matrix.shape),
                "dtype": str(seg_matrix.dtype),
                "all_finite": bool(np.isfinite(seg_matrix).all()),
                "norm_min": float(seg_norms.min()),
                "norm_max": float(seg_norms.max()),
                "file": seg_npz.name,
                "size_bytes": seg_npz.stat().st_size,
            },
        },
        "elapsed_seconds": round(time.time() - start_time, 2),
    }
    metadata_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"Done in {metadata['elapsed_seconds']}s: "
        f"{crop_npz.name} ({crop_npz.stat().st_size} B), "
        f"{seg_npz.name} ({seg_npz.stat().st_size} B), "
        f"{manifest_csv.name} ({len(manifest_rows)} rows)"
    )


if __name__ == "__main__":
    main()
