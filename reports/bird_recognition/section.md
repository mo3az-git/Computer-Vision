# Part D: Bird species recognition and anchor matching

## Data and protocol
All bird experiments use the shared team partitions in [images.csv](../../splits/images.csv) and [bird_species.csv](../../splits/bird_species.csv) (195 species, 11,431 images under `CVDatasetFall26/`, seed 42). Two predicted-view pipelines are prepared and evaluated independently: YOLOv8n bounding-box crops (Member 3) and ResNet34-UNet RGB foregrounds on black (Member 2), each resized to 320 × 320 PNG ([01-prepare-bird-views.ipynb](../../notebooks/bird_recognition/01-prepare-bird-views.ipynb)).

### Bird Dataset Split (`splits/bird_species.csv`, `splits/images.csv`)

| Species group | Species | Total images | Shared split breakdown (train / val / test) | Valid crops | Valid segmented | Used in Part D |
|---|---:|---:|---|---:|---:|---|
| Base | 155 | 9,102 | 7,269 / 919 / 914 | 9,099 | 9,102 | Recognition training (min 40 imgs/species; all valid base images) |
| Validation (unseen) | 20 | 1,176 | 0 / 1,176 / 0 | 1,172 | 1,176 | Common valid set of 1,172 images for checkpoint, route & threshold selection |
| Test (unseen) | 20 | 1,153 | 0 / 0 / 1,153 | 1,153 | 1,153 | Held-out common valid set (1,153 images) for final frozen evaluation |
| **Total** | **195** | **11,431** | **7,269 / 2,095 / 2,067** | **11,424** | **11,431** | Zero species overlap across Base, Validation, and Test |

Base-species image-level validation/test partitions were included in this recognition training; they are not independent recognition test sets. Four validation images with missing detections are excluded from both routes in [coverage.csv](coverage.csv) so paired validation comparison uses identical denominators (1,172 images).

### Predicted Bird View Preparation (`01-prepare-bird-views.ipynb` / `training/prepare_bird_views.py`)

| Route | Source model | Input images | Valid views | Failures | Output format | Prep time (Kaggle CUDA) |
|---|---|---:|---:|---|---|---:|
| Crop | YOLOv8n (Member 3) | 11,431 | 11,424 (99.94%) | 7 `missing_detection` (2 base-train, 1 base-val, 4 val-species, 0 test-species) | 320 × 320 RGB PNG | 1,014.66 s |
| Segmented | ResNet34-UNet (Member 2) | 11,431 | 11,431 (100.00%) | 0 `empty_foreground` | 320 × 320 RGB PNG (black background) | 344.18 s |

## Training
Siamese ResNet18, no pretrained weights; 128-dimensional L2-normalized embeddings, 320 x 320 RGB input, ImageNet normalization. Squared-Euclidean triplet loss (margin 0.3), distance-weighted negative sampling below 1.1, fallback below 1.4, then uniform different-species fallback. Balanced batch: 24 species x 6 images = 144; 190 batches per epoch, 720 ordered anchor-positive triplets per batch. Per-species shuffled queues without duplicate images within a batch. AdamW (initial LR 0.0003, weight decay 0.01), MultiStepLR milestones 15 and 25, gamma 0.5. 30 epochs per route, seed 42; two independent CUDA workers on Kaggle Tesla T4 x2. Training augmentation: horizontal flip, affine (+/-10 degrees, 5% translation, scale 0.85-1.05), color jitter (0.15, 0.15, 0.1). Evaluation uses deterministic transforms.

| Route | Selected epoch | Selected training loss | Margin accuracy (%) | Last training loss | Last margin accuracy (%) | Train time (s) | Total epoch time (train + validation, s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Crop | 22 | 0.0839 | 68.04 | 0.0326 | 85.13 | 8222.40 | 8448.56 |
| Segmented | 26 | 0.0822 | 69.76 | 0.0560 | 77.93 | 7205.94 | 7385.09 |

Times are summed directly from per-epoch records in [crop/metrics.csv](crop/metrics.csv) and [segmented/metrics.csv](segmented/metrics.csv); workers ran concurrently. Checkpoints were selected by maximum mean validation open accuracy (77.815% crop; 76.30% segmented). The selected primary route is `crop`, fixed on validation in [policy.json](../../checkpoints/bird_recognition/policy.json).

## Validation and calibration
200 fixed 5-way episodes per shot (1 or 5 supports per known class, five queries per class, five unknown classes); 5,000 known and 5,000 unknown query observations per shot. Support and query images are disjoint within each episode. These observations reuse images across episodes. Cosine similarity is computed against L2-normalized mean support embeddings. The threshold sweep has 2,001 values from -1 to 1, step 0.001. Open accuracy is (K+U)/2; H-score is 2KU/(K+U), where K is correct known recognition and U unknown rejection. Thresholds maximize H-score on validation, ties resolved toward the higher threshold. No test-based tuning.

| Route | Shot | Threshold | Closed % | Known % | Unknown % | Open % | H-score % | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crop | 1 | 0.472 | 82.72 | 68.08 | 78.10 | 73.09 | 72.75 | 0.8468 |
| Crop | 5 | 0.558 | 92.90 | 80.66 | 84.02 | 82.34 | 82.31 | 0.9104 |
| Segmented | 1 | 0.523 | 82.04 | 65.92 | 76.04 | 70.98 | 70.62 | 0.8348 |
| Segmented | 5 | 0.609 | 91.46 | 79.80 | 82.26 | 81.03 | 81.01 | 0.9008 |

## Independent test: frozen H-score thresholds
| Route | Shot | Threshold | Closed % | Known % | Unknown % | Open % | H-score % | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crop | 1 | 0.472 | 85.10 | 72.40 | 79.00 | 75.70 | 75.56 | 0.8750 |
| Crop | 5 | 0.558 | 93.84 | 85.48 | 88.82 | 87.15 | 87.12 | 0.9478 |
| Segmented | 1 | 0.523 | 83.42 | 65.24 | 86.02 | 75.63 | 74.20 | 0.8662 |
| Segmented | 5 | 0.609 | 93.18 | 80.42 | 92.24 | 86.33 | 85.93 | 0.9450 |

Mean test open accuracy: crop 81.425%; segmented 80.98%. Crop recognizes known types more accurately in these tests; segmented rejects more unknowns.

## Individual anchor matching
For N distinct candidate species, one image per species; match or No match. For N=2,10,15, 1,000 match trials and 1,000 no-match trials per split and route. N=5 reuses 5-way 1-shot episodes. Thresholds calibrated on validation only.

| Route | N | Threshold | Closed % | Known % | Unknown % | Open % | H-score % | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Crop | 2 | 0.424 | 94.00 | 81.50 | 85.50 | 83.50 | 83.45 | 0.9208 |
| Crop | 5 | 0.472 | 85.10 | 72.40 | 79.00 | 75.70 | 75.56 | 0.8750 |
| Crop | 10 | 0.535 | 77.00 | 62.30 | 78.10 | 70.20 | 69.31 | 0.8427 |
| Crop | 15 | 0.580 | 72.80 | 57.30 | 80.20 | 68.75 | 66.84 | 0.8090 |
| Segmented | 2 | 0.412 | 93.60 | 80.50 | 85.20 | 82.85 | 82.78 | 0.9176 |
| Segmented | 5 | 0.523 | 83.42 | 65.24 | 86.02 | 75.63 | 74.20 | 0.8662 |
| Segmented | 10 | 0.569 | 75.20 | 58.70 | 83.80 | 71.25 | 69.04 | 0.8324 |
| Segmented | 15 | 0.620 | 70.10 | 48.60 | 84.00 | 66.30 | 61.57 | 0.8119 |

Candidate counts not calibrated directly use piecewise-linear interpolation (clamped to endpoint thresholds), a deployment heuristic rather than a measured result. Multiple images of the same class may change score distributions.

## Timing and evidence
Single prepared-image encoding (20 repetitions, CUDA): crop 9.93 ms; segmented 5.44 ms. Anchor + 10 prepared candidates: 35.35 / 35.34 ms. Encoding 1,153 test images: 4.95 / 3.48 s. Excludes detector and segmentation runtime.

## Artifacts and evidence
- **Code**: [prepare_bird_views.py](../../training/prepare_bird_views.py), [train_bird_fewshot.py](../../training/train_bird_fewshot.py), [evaluate_bird_fewshot.py](../../training/evaluate_bird_fewshot.py), [bird_model.py](../../src/bird_model.py), [bird_recognition.py](../../src/bird_recognition.py)
- **Notebooks**: [01-prepare-bird-views.ipynb](../../notebooks/bird_recognition/01-prepare-bird-views.ipynb), [02-train-bird-fewshot-dual-t4.ipynb](../../notebooks/bird_recognition/02-train-bird-fewshot-dual-t4.ipynb), [03-final-few-shot-test.ipynb](../../notebooks/bird_recognition/03-final-few-shot-test.ipynb)
- **Checkpoints and policy**: [bird_crop](../../checkpoints/bird_crop/best_model.pth), [bird_masked](../../checkpoints/bird_masked/best_model.pth), [policy.json](../../checkpoints/bird_recognition/policy.json)
- **Tables and JSON**: [route_comparison.csv](route_comparison.csv), [best_calibration_comparison.csv](best_calibration_comparison.csv), [coverage.csv](coverage.csv), [validation_calibration.csv](validation_calibration.csv), [test_comparison.csv](test_comparison.csv), [matching_comparison.csv](matching_comparison.csv), [inference_times.csv](inference_times.csv), [training_time.csv](training_time.csv), [test_results.json](test_results.json), [frozen_thresholds.json](frozen_thresholds.json)
- **Summary figures**: [fewshot_comparison.png](fewshot_comparison.png), [anchor_candidate_count.png](anchor_candidate_count.png), [roc_1shot.png](roc_1shot.png), [roc_5shot.png](roc_5shot.png)
- **Per-route evidence**: [crop/](crop/training.png), [crop timing](crop/timing.csv), [crop match example](crop/crop_example_correct_match.png), [crop no-match example](crop/crop_example_correct_no_match.png); [segmented/](segmented/training.png), [segmented timing](segmented/timing.csv), [segmented match example](segmented/segmented_example_correct_match.png), [segmented no-match example](segmented/segmented_example_correct_no_match.png)

## Integration and limitations
The exam script accepts raw images and prepares the selected view using the team's detector or segmentation model. Both routes are retained. Named subclass recognition requires explicitly supplied labeled reference images (`BIRD_REFERENCE_DIR`); the project does not specify a fixed 155-species gallery. The named-reference interface returns the best class by default (closed-set), or applies a separately calibrated threshold explicitly provided by the caller. The anchor threshold must not be reused for an arbitrary labeled reference gallery. No independent base-species or whole-pipeline recognition accuracy is claimed. End-to-end verification requires the actual reference set and all team checkpoints. The segmented validation curve fluctuates; the best checkpoint is retained and the cause was not investigated.
