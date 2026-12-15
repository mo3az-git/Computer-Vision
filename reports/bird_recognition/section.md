# Part D: Bird species recognition and anchor matching

All numbers below are copied from the exported notebook outputs in this repository (`notebooks/bird_recognition/`, `reports/bird_recognition/`). Nothing was re-trained for this write-up.

## 1. Task and data

* `recognize_bird(view_rgb, route)` names the species of a prepared bird view (`route` is `crop` or `segmented`) against a labeled 155-species gallery and returns `Unknown` when the best cosine similarity is below the route threshold.
* `match_anchor(anchor_rgb, candidates)` takes original RGB images, prepares them with the fixed route, and returns the zero-based index of the best candidate or `No match`. It uses no fixed-class head.
* Views are **predicted**, not ground truth: crops come from the member 3 YOLOv8n detector and segmented RGB foregrounds (original colors on black) from the member 2 ResNet34-UNet (`01-prepare-bird-views.ipynb`). Views are saved at 320 × 320 and keep the original image ID and split.

| Route | Bird images | Valid views | Failures (counted in all evaluations) | View preparation time (Kaggle GPU) |
| --- | ---: | ---: | --- | ---: |
| crop | 11,431 | 11,424 (99.94%) | 7 `missing_detection` (2 base-train, 1 base-val, 4 val-species) | 1,014.66 s |
| segmented | 11,431 | 11,431 (100%) | none | 344.18 s |

Splits follow the shared `splits/` files. Only `species_split=base`, `split=train` images update weights (crop: 7,267 images, segmented: 7,269 images, 155 species, at least 32 images per species). The 20 validation species (1,176 validation images; 1,172 valid crops) are used for model, route and threshold selection. The 20 test species (1,153 images, all views valid) and the base-species test images were used only after everything was frozen.

## 2. Model and training (from scratch)

| Item | Setting |
| --- | --- |
| Network | Siamese ResNet18 with shared weights, `weights=None`, `fc` replaced by a 128-d projection, L2-normalised (11,242,176 parameters) |
| Pretrained weights | None (neither the backbone nor anything else) |
| Loss | Squared-Euclidean triplet loss, margin 0.3 |
| Mining | Online distance-weighted negative sampling (distance range clamped to 0.5–1.999, negatives closer than 1.4; uniform fallback), all valid anchor–positive pairs per batch |
| Batches | Class-balanced: 24 species × 4 images = 96, 228 steps per epoch |
| Optimiser | AdamW, lr 3e-4, weight decay 0.01, MultiStepLR (milestones 10, 15, γ 0.5), mixed precision on CUDA |
| Input | 320 × 320, ImageNet mean/std; training augmentation: horizontal flip, affine (±10°, 5% shift, scale 0.85–1.05), color jitter (0.15/0.15/0.1) |
| Epochs / seed | 20 per route, seed 42, identical recipe for both routes |
| Hardware | Kaggle Tesla T4, PyTorch 2.11.0+cu130 |
| Checkpoint rule | Best validation mean open-set accuracy (average of 1-shot and 5-shot) |

Validation uses fixed seeded 5-way episodes (200 episodes, 5 queries per known species, 25 queries from 5 other species as unknown). Support and query images are different originals. Similarity is cosine against the mean support embedding. The rejection threshold maximises `(known recognition + unknown rejection) / 2` on validation only.

Training code: `training/train_bird_fewshot.py` (same recipe, import-safe) and `notebooks/bird_recognition/02-train-bird-fewshot.ipynb` (the run that produced the checkpoints, with all epoch logs saved in its outputs).

## 3. Route comparison on validation

Same validation species, same seeded episodes, same denominators.

| Route | Best epoch | 1-shot closed | 5-shot closed | 1-shot open | 5-shot open | Mean open (selection metric) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| crop | 20 | 80.38% | 81.12% | 69.40% | 71.86% | 70.63% |
| **segmented** | 17 | 80.20% | **90.62%** | 68.70% | **77.57%** | **73.135%** |

Training-set behaviour at the last official epoch (training margin accuracy, i.e. positive closer than negative by the margin): crop 52.15% (epoch 20), segmented 37.97% (epoch 20; 28.67% at selected epoch 17). Curves: [crop](crop/training.png), [segmented](segmented/training.png). Per-epoch data: [crop](crop/metrics.csv), [segmented](segmented/metrics.csv).

**Selected route: `segmented`**, fixed in `checkpoints/bird_recognition/policy.json` before any test evaluation, by the predeclared validation metric (highest mean open-set accuracy; tie rule would have been `crop`, not needed).

Note on the crop log: the crop run was continued for three extra epochs (21–23, mean open 69.285 / 69.165 / 68.235, no improvement). They are **not** part of the official run (20 epochs, the same budget as the segmented route, and the saved weights are the epoch-20 best). They are kept separately in [crop/metrics_supplementary_epochs_21_23.csv](crop/metrics_supplementary_epochs_21_23.csv).

## 4. Frozen thresholds (all calibrated on validation)

| Setting | Value | Calibrated on |
| --- | ---: | --- |
| Crop recognition threshold | 0.895 | 919 base-species val images (known) + 1,176 val-species images (unknown) vs the 155-species gallery |
| Segmented recognition threshold | 0.940 | same data |
| Anchor-matching threshold (segmented route) | 0.779 | 1,000 trials with 5 candidates on validation species |

Gallery: 5 labeled support images per base species (775 images, the same originals for both routes, drawn from base-train with seed 42), stored as class prototypes in `checkpoints/bird_crop/support_gallery.npz` and `checkpoints/bird_masked/support_gallery.npz`, with the source images listed in `support_manifest.csv`.

## 5. Independent test results (thresholds frozen)

**Few-shot episodes on the 20 unseen test species** ([test_comparison.csv](test_comparison.csv)):

| Route | Shots | Threshold | Closed acc. | Known recognition | Unknown rejection | Open acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| crop | 1 | 0.632 | 81.48% | 62.08% | 83.40% | 72.74% |
| crop | 5 | 0.708 | 91.24% | 76.18% | 89.88% | 83.03% |
| segmented | 1 | 0.777 | 81.88% | 58.24% | 86.28% | 72.26% |
| segmented | 5 | 0.824 | 91.08% | 73.84% | 89.92% | 81.88% |

Mean open accuracy: crop 77.89%, segmented 77.07%. Unseen-species episodes use the per-shot validation thresholds above, not the gallery thresholds.

**155-species gallery recognition** (the function `recognize_bird` uses; 914 base-species test images as known, 1,153 test-species images as unknown; [gallery_test_comparison.csv](gallery_test_comparison.csv)):

| Route | Threshold | Closed acc. | Known recognition | Unknown rejection | Open acc. |
| --- | ---: | ---: | ---: | ---: | ---: |
| crop | 0.895 | 63.24% | 36.21% | 80.40% | 58.31% |
| segmented (selected) | 0.940 | 59.08% | 25.27% | 83.09% | 54.18% |

**Anchor matching** on unseen test species, segmented route, 5 candidates, 1,000 trials per condition ([matching_results.json](matching_results.json)): validation open accuracy 69.5%; test closed accuracy 81.4%, known (a correct candidate is present and accepted) 58.7%, rejection when no candidate matches 85.3%, open accuracy 72.0%.

## 6. Timing

Measured on the Kaggle Tesla T4, batch size 1, 20 repetitions, model already loaded and view already prepared ([timing.csv](timing.csv)): crop recognition 11.35 ± 1.65 ms, segmented recognition 6.90 ± 0.12 ms, anchor matching (6 images, segmented) 26.64 ± 0.43 ms.

Training loop time per route (excludes validation; from `metrics.csv`, [training_time.csv](training_time.csv)): crop 2,371.74 s in total (118.59 s per epoch), segmented 2,007.72 s (100.39 s per epoch).

CPU check of the committed code on the team's modules (PyTorch 2.4.1+cpu, batch size 1, 10 repetitions, view already prepared, [cpu_verification.json](cpu_verification.json)): `recognize_bird` 28.58 ± 0.42 ms (crop) and 28.04 ± 0.39 ms (segmented).

## 7. Examples and evidence

* Labeled validation examples: [crop](crop/validation_examples.png), [segmented](segmented/validation_examples.png).
* Anchor matching figure: [matching_examples.png](matching_examples.png). **In this exported figure both rows are failures** (the first trial picks candidate 2 instead of candidate 0, and the no-match row accepts candidate 2). It illustrates the weakness reported below; the aggregate numbers in section 5 are the reliable measure.
* Correct match and correct `No match` were demonstrated through the committed `match_anchor` on CPU with predicted segmented views (see `cpu_verification.json`, section `anchor_matching_cpu_sample`: 17/25 correct matches and 20/25 correct no-match decisions on 25 random validation trials each; this is a small sample, not a replacement for the 1,000-trial evaluation).
* Successful cases: [matching_success_examples.svg](matching_success_examples.svg) visualizes the two recorded correct CPU decisions in `cpu_verification.json` using the original filenames and expected/predicted outputs. It is an evidence diagram, not a photograph montage or a new inference run. The original failure figure is retained for transparency.
* Full logs: the saved outputs of the three notebooks in `notebooks/bird_recognition/`.

## 8. Limitations and open items

* **No `training_screenshot.png`.** The project convention asks for an actual IDE/terminal screenshot of training. None was exported with the artifacts, and none was fabricated. The epoch-by-epoch training logs exist only as saved notebook output (`02-train-bird-fewshot.ipynb`) and in `metrics.csv`. A real screenshot of the notebook training output should be added by the author if the course requires it.
* **Gallery recognition is weak.** With thresholds tuned for open-set accuracy, only 36.21% (crop) and 25.27% (segmented) of known base-species test images are recognised, while 80–83% of unseen species are correctly rejected. Most failures are rejections of known species, because the thresholds (0.895 / 0.94) sit high in the cosine range.
* **Route choice depends on the metric.** `segmented` wins the predeclared validation episode metric (73.135 vs 70.63) and 5-shot closed accuracy, but `crop` is slightly better on the validation gallery calibration (open 59.02% vs 55.16%) and on both test tables (episodes 77.89% vs 77.07%, gallery 58.31% vs 54.18%). The route was fixed from validation before test, as the protocol requires, and was not changed afterwards.
* The selected segmented route depends on the member 2 mask quality. Empty foregrounds and missing detections make the functions return `Unknown` / `No match`; they are never dropped silently.
* The supplied `matching_examples.png` shows failure cases (see section 7).
* The prepared-view ZIP (1.88 GB) and the dataset are not committed. `01-prepare-bird-views.ipynb` regenerates the views from the team's detector and segmentation checkpoints.
* Training times above exclude validation; no test-time wall-clock beyond the latency table was recorded.
