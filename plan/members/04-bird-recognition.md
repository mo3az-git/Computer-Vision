# 04 · Bird species recognition and anchor matching

**Start with `training/train_bird_fewshot.py`.** Prepare labeled support and query images, train one run on detected crops and another on segmented RGB birds, and compare the two on the same validation queries.

## Files you write

| Path | What goes in this file | Who uses it |
| --- | --- | --- |
| `training/train_bird_fewshot.py` | Start here. Prepare labeled support and query images, train one run on detected crops and another on segmented RGB birds, and compare the two on the same validation queries. Also mirrored by `training/prepare_bird_views.py` and `training/evaluate_bird_fewshot.py`. | Output two model checkpoints and the settings consumed by member 6. |
| `src/bird_recognition.py` | Implement `recognize_bird(view_rgb, route)` for a species prediction (via `BIRD_REFERENCE_DIR` labeled references) and `match_anchor(anchor_rgb, candidates)` for the best candidate or `No match`. Load the right checkpoint and calibrated H-score thresholds; apply the same preprocessing to anchors and candidates. | Member 6 calls the first function from the integrated exam and the second from the unseen-bird exam. |

## Files you read

Read bird labels from `CVDatasetFall26/dataset_manifest.csv`, `splits/images.csv` and `splits/bird_species.csv`. Import `detect_bird` from member 3 and `segment_animal` from member 2. Begin with the species split and support/query loader while waiting for their checkpoints. Keep support and query images separate and reserve unseen rehearsal species from recognizer training.

## Files your code produces

| Path | Contents |
| --- | --- |
| `checkpoints/bird_crop/` | Save the crop-route model (`best_model.pth`), validation summary (`best_results.json`), and calibrated `thresholds.json` / `matching_thresholds.json`. |
| `checkpoints/bird_masked/` | Save the segmented-route model (`best_model.pth`), validation summary (`best_results.json`), and calibrated `thresholds.json` / `matching_thresholds.json`. |
| `checkpoints/bird_recognition/policy.json` | Record `selected_route` (`crop` or `segmented`), validation accuracies, H-score thresholds for 1/5-shot and N=2/5/10/15 anchor matching, and `no_match_threshold`. Keep the selection fixed during the exam. Document a fixed tie choice (`crop`) if validation accuracies tie. |

## Recommended implementation and evaluation

- Implemented: Siamese ResNet18 trained from scratch (`weights=None`), shared backbone, 128-dimensional L2-normalized embeddings, squared-Euclidean triplet loss (margin 0.3), two-stage online distance-weighted negative sampling (< 1.1, fallback < 1.4, then uniform fallback), class-balanced batches with persistent per-species shuffled queues (24 species × 6 images = 144), AdamW (3e-4, weight decay 0.01), MultiStepLR (15, 25; gamma 0.5), 320 × 320 inputs, 30 epochs per route on all valid `species_split=base` images (9,099 crop / 9,102 segmented), seed 42, dual T4 GPU training. Select checkpoints and route only on the 20 unseen validation species.
- Use only `species_split=base` and `split=train` for learning weights. The 20 validation species are for model/route/threshold selection; the 20 test species are never used for those decisions. Base species' held-out images can be evaluated separately for seen-species recognition. Pretraining may have exposed the backbone to some categories; describe unseen species as unseen during project-specific training.
- Start code with ground-truth boxes/masks while waiting for the other members. Label this as a development/oracle baseline, not the required predicted-view result. Final crop and segmented experiments must use outputs of members 3 and 2 respectively, with a consistent original-image ID for each view.
- For comparable few-shot experiments, generate reproducible 5-way 1-shot and 5-way 5-shot episodes (or another explicitly documented protocol) with the same species, support/query IDs and random seeds for both routes. Support and query must be distinct original images. Use labeled support embeddings; compare normalized query embeddings with support embeddings or class prototypes by cosine similarity. Test support is inference-only and must never update the model or calibrate a threshold.
- Use identical query denominators; record missing detections and empty foregrounds as failures, not silently discarded examples. Report coverage and optionally conditional accuracy separately. Report base/seen and unseen evaluations separately; choose the fixed integrated route by a predeclared validation metric on the same queries. If equal, retain a fixed tie choice before test.
- Calibrate a cosine similarity no-match threshold on validation episodes that contain both a correct candidate and no correct candidate. Freeze it for test. Document candidate counts, similarity score, rejection rule, and match/no-match metrics. For the independent anchor task, apply the same view preparation to anchor and candidates as used by the chosen model (including upstream predictions if needed).
- `recognize_bird(view_rgb, route)` uses explicitly supplied labeled reference images (`BIRD_REFERENCE_DIR` or `reference_dir`) to build on-demand class prototypes and returns a species name (or `Unknown` if invalid or below an explicitly supplied threshold); no fixed 155-species gallery is shipped because all valid base images were used for training. `match_anchor(anchor_rgb, candidates)` returns the zero-based index of the best matching candidate or the string `No match`; align the convention with member 6 before integration. The latter must not depend on a fixed training-class softmax head.
- Persist the two checkpoint files, reference/support embeddings or source IDs and preprocessing configuration, fixed episodes, validation scores, threshold and selected route. Include route-specific metrics/timing and final independent test results. See [shared protocol](../training-protocol.md).

## Committed results and handoff status

Both checkpoints (`crop` epoch 22, `segmented` epoch 26), the Python modules (`training/prepare_bird_views.py`, `training/train_bird_fewshot.py`, `training/evaluate_bird_fewshot.py`, `training/build_bird_prototypes.py`, `src/bird_model.py`, `src/bird_recognition.py`), all three executed notebooks (`notebooks/bird_recognition/`), `checkpoints/bird_recognition/policy.json`, and the complete 195-species deployment support prototypes (`checkpoints/bird_recognition/prototypes_{crop,segmented}.npz`, `support_manifest.csv`, `support_metadata.json`) are on `main`. Validation mean open-set accuracy: `crop` 77.815% (epoch 22), `segmented` 76.30% (epoch 26); `crop` is the frozen matching route. Calibrated H-score thresholds for `crop`: 1-shot / N=5 `0.472`, 5-shot `0.558`, anchor N=2 `0.424`, N=10 `0.535`, N=15 `0.580`. Unseen test (`crop`, H-score thresholds): 1-shot open 75.70% (AUC 0.8750), 5-shot open 87.15% (AUC 0.9478), anchor N=2/10/15 open accuracy 83.50% / 70.20% / 68.75%. Integrated inference in `test_integrated.py` automatically uses the stored 195-species deployment prototypes for both `crop` and `segmented` routes (closed-set cosine nearest-prototype lookup, with optional `--reference-dir` / `BIRD_REFERENCE_DIR` override), while `match_anchor` / `test_unseen_birds.py` remains completely gallery-free and accepts the official single-folder `Anchor.<ext>` + *N* candidate filenames layout. See [report](../../reports/bird_recognition/section.md) for full methodology, metrics, timing, and limitations.

## Your report evidence

Write your English results section in `reports/bird_recognition/section.md` for member 6. Store the evidence in `reports/bird_recognition/crop/` and `reports/bird_recognition/segmented/`. For each run, use `training_screenshot.png` for a screenshot of actual training, `training.png` for metric curves, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Send member 6 the two prediction functions, both checkpoint folders and `policy.json`. Member 4 selects the route from validation and owns the similarity and rejection logic. Member 6 reads the selection and writes the exam files.

## Ready for the team when

Report training and validation recognition accuracy for both routes on the same split. Demonstrate an anchor with a correct match and an anchor without a matching candidate. Preserve evidence for both runs.

[Back to the team plan](../README.md)
