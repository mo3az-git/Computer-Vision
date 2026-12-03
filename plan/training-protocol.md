# Shared training and evaluation protocol

This document records the team implementation conventions and recommended starting architectures. The official assignment remains [ProjectDescriptionFall2026.pdf](ProjectDescriptionFall2026.pdf); recommendations do not add grading requirements. Owners may adjust architectures and hyperparameters for hardware/course constraints and document the final choices. Do not change the shared splits or public interfaces without coordinating with affected owners.

## 1. Dataset and splits (member 1 owns these)

Use the actual `splits/images.csv` (one original-image row with `split=train|val|test`), `splits/bird_species.csv` (`subclass,species_split` with `base|val|test`) and `splits/labels.json`. Do not create independent random splits, move originals or copy the whole dataset into new train/val trees. Paths in the source manifest and exported splits are relative to **CVDatasetFall26/**, not the repository root:

```python
ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "CVDatasetFall26"
image_path = DATASET_PATH / row["image_path"]
mask_path = DATASET_PATH / row["mask_path"]
```

Check `bbox_path` is nonempty before resolving it. Convert grayscale images to RGB. There are 8 grayscale bird images and 13 empty pet masks; document exclusions for segmentation and preserve original image IDs.

Seed 42. For base birds and all cat/dog breeds, split images approximately 80/10/10 within subclass; 20 validation bird species and 20 test bird species are reserved in full, across all models, as a team design decision.

| Parent | Train | Val | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Birds | 7,269 | 2,095 | 2,067 | 11,431 |
| Cats | 1,369 | 169 | 176 | 1,714 |
| Dogs | 3,300 | 417 | 402 | 4,119 |
| Total | 11,938 | 2,681 | 2,645 | 17,264 |

| Bird species group | Species | Train images | Val images | Test images |
| --- | ---: | ---: | ---: | ---: |
| Base | 155 | 7,269 | 919 | 914 |
| Validation | 20 | 0 | 1,176 | 0 |
| Test | 20 | 0 | 0 | 1,153 |

The generated files were checked for 17,264 unique image paths and zero reserved-species split violations. This does not guarantee absence of duplicate image content. All augmented, cropped, masked or cached views inherit the original image's split. The independent test split is not used to fit weights, select architecture, tune thresholds, or choose checkpoints/routes. Use validation for those decisions; report test metrics after freezing them. For unseen bird recognition, support examples at test are permitted as inference-time reference data only, and never overlap query originals.

## 2. Stable labels and interfaces

The actual label map contains `parent` (Birds=0, Cats=1, Dogs=2), `segmentation` (Background=0, Birds=1, Cats=2, Dogs=3), and `subclasses` (per-parent subclass-to-ID dictionaries). Keep IDs unchanged. Public inference inputs are RGB uint8 NumPy arrays of shape H x W x 3, values 0–255. Convert OpenCV BGR at I/O boundaries; apply each model's own preprocessing inside its function.

| Module | Public function | Return |
| --- | --- | --- |
| parent_classifier | `predict_parent(image_rgb)` | `Bird`, `Cat`, or `Dog` |
| segmentation | `segment_animal(image_rgb, parent_class)` | Proposed tuple: class ID mask and original-color RGB foreground |
| bird_detection | `detect_bird(image_rgb)` | Proposed tuple: found bool, inclusive original-coordinate bbox, RGB crop, RGB visualization; None bbox/crop on failure |
| bird_recognition | `recognize_bird(view_rgb, route)` | Species name; route is `crop` or `segmented` |
| bird_recognition | `match_anchor(anchor_rgb, candidates)` | Proposed zero-based candidate index or `No match` |
| pet_recognition | `predict_breed(foreground_rgb, parent_class)` | Breed name in the supplied parent class |

Owners 2–6 should confirm proposed tuple/index conventions before integrating existing code. Keep the actual source function signatures. Segmentation masks use nearest-neighbor resizing; use original colors on black for recognition, not a colorized mask. Report no detections and empty foregrounds, with coverage and all-query metrics. A development baseline using ground-truth annotations is not a substitute for the required predicted-view evaluation.

## 3. Training and evidence

Prefer transfer learning where allowed. Each task card gives a recommended architecture, not an enforced architecture. Save exact preprocessing, configuration, label mappings, random seed and checkpoint selection metric. Training-only augmentations must preserve annotation alignment. Load saved weights in evaluation mode for inference, without downloading unrelated weights or retraining on import. Save CPU-loadable state dictionaries or the framework's documented portable checkpoint format; record dependency versions and device/backend. Start with a small batch and increase as memory permits. Windows users may start with `num_workers=0` unless using a guarded main; use CPU or supported CUDA/DirectML builds appropriate to hardware. Do not assume one GPU backend works for all models.

Use the following evidence convention consistently in every task/route report folder:

| File | Contents |
| --- | --- |
| `training_screenshot.png` | Actual IDE or terminal screenshot of training (additional screenshots if needed) |
| `training.png` | Training/validation metric curves where available, not a substitute for the screenshot |
| `metrics.csv` | Epoch-level training and validation metrics |
| `timing.csv` | Measured training and validation times; test and inference time may be in the report or test metrics |
| `test_metrics.json` or CSV | Independent test metrics, denominators and failure counts |
| `validation_examples.png` | Labeled validation examples; include test examples as appropriate |
| `section.md` | English methods, split counts, configuration, results, timing, limitations and links to evidence |

Record actual measured values; do not fabricate missing measurements. Separate model loading, preprocessing and inference timings where meaningful; report batch size and device. For recognition route comparisons use the same image IDs, support/query episodes and denominator. For few-shot models report one-shot/few-shot settings, route scores and threshold calibration, and keep final test species independent of selection.

## 4. Git and handoff

Member 1 publishes shared CSVs and label map first; everyone pulls before training. Work on the files listed in your [task card](README.md), preferably in a personal feature branch. Do not overwrite others' modules. Commit source, documented settings, compact metrics/figures and portable checkpoints or an agreed retrieval method. Do not commit virtual environments, cache directories, duplicated datasets, credentials, or bulk generated views. GitHub's normal per-file size limit must be respected; coordinate Git LFS or a documented shared storage link for larger model files. Member 6 documents the exact setup, retrieval and exam commands.

Member 1 local results are available: parent ResNet18 validation 99.74%, independent test 99.81%, CPU single-image latency 20.94 ms. Verify the actual committed artifacts before marking the handoff complete. Members 2/3 can train independently; member 5 starts original-image baseline and member 4 starts loader/pair/episode development with annotations until predicted views arrive. Member 6 can implement output handling in parallel.
