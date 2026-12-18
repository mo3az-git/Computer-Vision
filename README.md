# Fine-grained Animal Recognition (Computer Vision, Fall 2026)

Multi-stage animal recognition pipeline:
1. Parent classification (`Bird`, `Cat`, or `Dog`) via ResNet18 (`src/parent_classifier.py`).
2. Multi-class semantic segmentation (4 classes: Background, Bird, Cat, Dog) via ResNet34-UNet (`src/segmentation.py`).
3. **Birds:** YOLOv8n bird detection (`src/bird_detection.py`) + two independent Siamese ResNet18 routes (`crop` and `segmented`) matched by cosine similarity against stored 195-species 5-shot deployment prototypes (`src/bird_recognition.py`).
4. **Cats & Dogs:** Two independent EfficientNet-B0 breed classifiers (`original` whole image and `segmented` foreground, `src/pet_recognition.py`).

## Environment Setup

Python 3.12 is recommended.

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Required checkpoints, labels, and deployment prototype files:

```text
checkpoints/parent/best_model.pth
checkpoints/segmentation/best_model.pth
checkpoints/detection/bird_yolov8n/weights/best.pt
checkpoints/pet_original/best_model.pth
checkpoints/pet_masked/best_model.pth
checkpoints/bird_crop/best_model.pth
checkpoints/bird_masked/best_model.pth
checkpoints/bird_recognition/policy.json
checkpoints/bird_recognition/prototypes_crop.npz
checkpoints/bird_recognition/prototypes_segmented.npz
splits/labels.json
```

Place `CVDatasetFall26/` in the project root only if regenerating prototypes or running dataset-backed evaluation scripts.

## Unified Runner (`run.py`)

Run both default demo exams (`test_images/` and `anchor.jpg` + `anchor_images/`, or `individual_test/` if present):

```bash
python run.py
```

Run either exam cleanly with custom folders without editing source code:

```bash
# Integrated Test only (Exam 1)
python run.py --mode integrated --integrated-dir <images_dir> --integrated-out <output_dir> --no-open --no-pause

# Individual Unseen-Bird Test only (Exam 2, official single-folder layout)
python run.py --mode individual --individual-dir <input_dir> --individual-out <output_dir> --no-open --no-pause
```

`run.py` validates that all required checkpoints and prototypes exist before running, preserves existing directories, and exits non-zero if any exam script fails.

## Exam 1: Integrated Test

```bash
python scripts/test_integrated.py <images_dir> [output_dir] [--reference-dir <dir>]
```

- **Expected input directory:** A flat folder containing any number of animal images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, case-insensitive extensions). No ground-truth boxes, masks, or labels are required.
- **Default output directory:** `results/integrated/`
- **Per-image output layout (`<output_dir>/<image_id>/`):**
  - `<image_id>.txt`:
    - Line 1: predicted parent class (`Bird`, `Cat`, or `Dog`)
    - Line 2 (Bird): `<crop_prediction>, <segmented_prediction>`
    - Line 2 (Cat/Dog): `<original_prediction>, <segmented_prediction>`
  - `segmentation.png`: predicted colorized 4-class segmentation mask (black background, red bird, green cat, blue dog).
  - `detection.jpg`: predicted bounding-box visualization (birds only).
- **CSV diagnostics:** `<output_dir>/predictions.csv` (all images) and `<output_dir>/bird_predictions.csv` (birds). Conflicting stems (e.g., `bird.jpg` and `bird.png`) are disambiguated automatically.

**Inference rules:** By default, bird inference loads `checkpoints/bird_recognition/prototypes_crop.npz` (`195 × 128`) and `checkpoints/bird_recognition/prototypes_segmented.npz` (`195 × 128`) independently and assigns the highest-cosine-similarity species across all 195 species (closed-set; five-way rejection thresholds are not applied). Optional `--reference-dir` or `BIRD_REFERENCE_DIR` overrides the default prototypes. Missing bird detections or empty bird foregrounds return `Unknown`. Cats and dogs run both `checkpoints/pet_original/` and `checkpoints/pet_masked/`; if a pet segmentation foreground is empty, the segmented branch falls back to the original RGB image and sets `foreground_empty=True` / `segmented_fallback_used=True` in CSV diagnostics.

## Exam 2: Individual Unseen-Bird Test (Anchor Matching)

Official single-folder mode (`Anchor.<ext>` + *N* `<Class_Name>.<ext>` candidate files in one folder):

```bash
python scripts/test_unseen_birds.py <input_dir> [--output-dir <dir>]
```

Legacy two-argument mode (still supported):

```bash
python scripts/test_unseen_birds.py <anchor_image> <candidates_dir> [--output-dir <dir>]
```

- **Expected single-folder input layout:**
  ```text
  individual_test/
  ├── Anchor.jpg              # case-insensitive stem "anchor" and extension
  ├── Rock_Wren.jpg
  ├── Nashville_Warbler.jpg
  └── Scotts_Oriole.png
  ```
- **Outputs (`results/unseen_birds/` by default):**
  - `result.txt`: matched candidate class name (`path.stem`, without extension) or `No match`.
  - `diagnostics.json`: anchor filename, valid candidate counts, best candidate class & cosine similarity score, applied H-score threshold, and per-candidate scores (always recording closest candidate & score even when `No match`).

This test is gallery-free (it never uses the 195-species deployment prototypes): the *N* supplied candidates themselves act as the support set on the frozen `crop` route (`checkpoints/bird_recognition/policy.json`) with validation-calibrated candidate-count-dependent H-score thresholds (`N=2: 0.424`, `N=5: 0.472`, `N=10: 0.535`, `N=15: 0.580`; piecewise-linear interpolation/clamping otherwise). Missing, corrupted, or ambiguous (`>1`) anchor files exit cleanly with explicit error diagnostics.

## Regenerating the 195-Species Bird Support Prototypes

To deterministically rebuild `prototypes_crop.npz`, `prototypes_segmented.npz`, `support_manifest.csv`, and `support_metadata.json` from `CVDatasetFall26/` (seed `42`, 5 paired valid views per species):

```bash
python training/build_bird_prototypes.py
```

## Evaluation & Report Artifacts

```bash
python scripts/evaluate_end_to_end.py [--per-group N]   # independent shared pet test split
python scripts/evaluate_unseen_birds.py [--episodes 100] # unseen-species anchor matching
python training/evaluate_bird_fewshot.py --views-root <prepared_bird_views>
```

Final report: `reports/final_report.pdf` and per-task markdown sections in `reports/<task>/section.md`.
