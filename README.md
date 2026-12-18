# Fine-grained Animal Recognition (Computer Vision, Fall 2026)

Pipeline: parent classification (bird / cat / dog) -> multi-class segmentation ->
birds: detection + few-shot species recognition on the crop and on the segmented foreground;
cats and dogs: breed classification on the segmented foreground.

## Setup

Python 3.12 is recommended.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Place `CVDatasetFall26/` in the project root (needed only for the evaluation scripts).
Model files must be in `checkpoints/`:

```
checkpoints/parent/best_model.pth
checkpoints/segmentation/best_model.pth
checkpoints/detection/bird_yolov8n/weights/best.pt
checkpoints/pet_masked/best_model.pth
checkpoints/bird_recognition/policy.json
checkpoints/bird_crop/best_model.pth
checkpoints/bird_masked/best_model.pth
splits/labels.json
```

## Exam 1: integrated test

```
python scripts/test_integrated.py <images_dir> [output_dir] [--reference-dir <dir>]
```

Default output is `results/integrated/`. Per image `<image_id>/`:
`prediction.txt` (line 1 parent class, line 2 breed or the species from the fixed bird route,
line 3 for birds: both routes), `mask.png` (colorized), `mask_ids.png` (IDs 0-3),
`detection.jpg` (birds). Also `predictions.csv` (all images) and `bird_predictions.csv`.

Rules: the bird route is fixed from validation in `checkpoints/bird_recognition/policy.json` (`crop`). Pass `--reference-dir <dir>` or set `BIRD_REFERENCE_DIR` to override the reference directory (`species_name/image.jpg`) for named subclass inference in `test_integrated.py` (for example in PowerShell: `$env:BIRD_REFERENCE_DIR = 'C:\path\to\labeled_bird_references'`). When neither is supplied, `test_integrated.py` and `run.py` fall back to the bundled demonstration `bird_references/` folder (5 species, including `Pine_Grosbeak`, used only for out-of-the-box integration execution and not an independent benchmark or a 155-species gallery). The named-reference classifier is closed-set unless an explicitly calibrated threshold is supplied, while `src/bird_recognition.py::recognize_bird` itself requires an explicit directory or `BIRD_REFERENCE_DIR`. Individual anchor matching (`test_unseen_birds.py`) is gallery-free and uses the validation-calibrated H-score thresholds for 2, 5, 10, or 15 valid references (piecewise-linear interpolation/clamping for other counts). A missing detection or an empty bird foreground gives `Unknown`. For a cat or dog with an empty predicted foreground the full image is used, and this is flagged in `foreground_empty`. A failed image is recorded with its error, never skipped.

## Exam 2: unseen bird (anchor matching)

```
python scripts/test_unseen_birds.py <anchor_image> <images_dir>
```

Prints the best matching file name or `No match` and saves it to `results/unseen_birds/result.txt`.

## Evaluation (for the report)

```
python scripts/evaluate_end_to_end.py [--per-group N]   # results/end_to_end/
python scripts/evaluate_unseen_birds.py [--episodes 100] # results/unseen_birds/
```

`evaluate_end_to_end.py` evaluates the integrated cat/dog pipeline on the independent shared pet test split and reports parent and subclass accuracy. The shared base-bird image-level test split is not independent for the final bird embedding model, which used all valid base images; use `training/evaluate_bird_fewshot.py` and `reports/bird_recognition/section.md` for unseen-species bird metrics.

## Report

`reports/final_report.pdf` and the per-task sections in `reports/<task>/section.md`.
