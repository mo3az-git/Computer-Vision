# Animal Recognition Project — Six-Person Work Plan

Choose your member number below. Start with the first file in your row. The linked task card lists every source file you own, the existing files you read, the outputs your code creates and the person waiting for them.

## File ownership by member

| Member and task card | Start here | Other files this member owns |
| --- | --- | --- |
| [1 · Data splits and parent classifier](members/01-data-and-parent-classification.md) | `training/prepare_splits.py` | `training/train_parent.py`, `src/parent_classifier.py` |
| [2 · Animal segmentation](members/02-animal-segmentation.md) | `training/train_segmentation.py` | `src/segmentation.py` |
| [3 · Bird detection](members/03-bird-detection.md) | `training/train_bird_detector.py` | `src/bird_detection.py` |
| [4 · Bird species and anchor matching](members/04-bird-recognition.md) | `training/train_bird_fewshot.py` | `src/bird_recognition.py` |
| [5 · Cat and dog breeds](members/05-pet-breed-recognition.md) | `training/train_pet_breeds.py` | `src/pet_recognition.py` |
| [6 · Practical exam and final report](members/06-integration-and-delivery.md) | `scripts/test_integrated.py` | `scripts/test_unseen_birds.py`, `README.md`, `requirements.txt`, `reports/final_report.pdf` |

The existing [dataset folder](../CVDatasetFall26/) contains the originals plus `CVDatasetFall26/README.md` and `CVDatasetFall26/dataset_manifest.csv`. All other paths shown here are planned paths relative to the repository root.

Each source file has one owner. Other members import that owner’s prediction function. Each of members 1–5 also writes the English `section.md` and supplies the evidence in their assigned report folder. Member 6 uses those sections to assemble the final PDF.

## Working agreement

The team chose Python scripts for training and inference. Each model owner will capture screenshots of the actual training process in the IDE or terminal and save the training and validation metrics. Each teammate will write their own results section in English. The paths and interfaces below are proposed team conventions.

## Shared implementation decisions

Read [the shared training and evaluation protocol](training-protocol.md) before starting. The existing member assignments and exam requirements remain unchanged. Use the exact shared splits from member 1; model recommendations are starting points, not additional assignment requirements.

| Member | Recommended implementation | Key evaluation |
| --- | --- | --- |
| 1 | ImageNet-pretrained ResNet18, full fine-tuning, weighted cross entropy | Accuracy, per-class precision/recall/F1, confusion matrix |
| 2 | U-Net with ResNet34 encoder, if permitted | Per-class IoU, mIoU, Dice, foreground examples |
| 3 | YOLOv8n single-class bird detector, if permitted | Precision, recall, mAP50, mAP50-95, missed detections |
| 4 | Siamese ResNet18 from scratch (30 epochs, 24×6 balanced queue batches); squared-Euclidean triplet loss (margin 0.3); two-stage negative mining | 1-shot and 5-shot, same support/query episodes for both routes; H-score anchor matching (N=2, 5, 10, 15) |
| 5 | EfficientNet-B0 pretrained classifier, original and segmented inputs | Per-parent breed accuracy and macro F1 |
| 6 | RGB inference interfaces and portable checkpoint loading | Both exam scripts, routing and failure handling |

Member 1 has committed the shared splits, parent checkpoint, inference code and report (99.74% validation and 99.81% independent test accuracy; ResNet18). Member 4 has committed the final dual-T4 triplet-loss checkpoints (`crop` epoch 22, `segmented` epoch 26), Python modules (`training/prepare_bird_views.py`, `training/train_bird_fewshot.py`, `training/evaluate_bird_fewshot.py`, `src/bird_recognition.py`), notebooks, frozen `policy.json`, and full report evidence; `crop` was selected by validation (77.815% vs 76.30% mean open accuracy), with H-score calibrated thresholds and `BIRD_REFERENCE_DIR` for named subclass recognition. Integration and final delivery remain member 6's responsibility.

## Repository map

The existing `CVDatasetFall26/` folder is the input for all six members. The manifest links images to masks and bird boxes and flags empty masks and grayscale images. The [Fall 2026 project handout](ProjectDescriptionFall2026.pdf) lists the assignment requirements and practical exam deliverables. The following tree shows where the team would add its work, with paths relative to the Git repository root.

```text
CVDatasetFall26/                  Existing source data and dataset guide
training/                         Training and data-preparation entry points
src/                              Prediction functions called by teammates
splits/                           Shared partitions and label map (member 1)
checkpoints/                      Saved models, reference data and selected bird route
scripts/                          Both practical exam entry points (member 6)
results/integrated/               Per-image text files, masks, bird boxes and predictions CSV
reports/                          Per-owner evidence and the combined report
README.md                         Project setup and exam commands (member 6)
requirements.txt                  Project dependencies (member 6)
```

## Member 1 · Data preparation and parent classification

**Read.** Start from `CVDatasetFall26/dataset_manifest.csv` and its `image_path`, `parent_class`, `subclass` and `empty_mask` columns. All three parent classes participate.

**Own.** `training/prepare_splits.py`, `training/train_parent.py`, and `src/parent_classifier.py`. Produce `splits/images.csv` with one row per image and its training, validation or test assignment, and `splits/labels.json` with stable class labels. The split script should also write `splits/bird_species.csv` using the species selection agreed with member 4 for the unseen-species rehearsal.

**Hand off and verify.** Give the splits and label map to members 2–5 before training. Keep each source image and all its derived views in the same partition. Give member 6 `predict_parent(image_rgb)` and the checkpoint in `checkpoints/parent/`. Verify the saved model on held-out images. Deliver split counts and percentages, validation accuracy, labeled validation examples, timing and training screenshots in `reports/parent/`.

## Member 2 · Four-class animal segmentation

**Read.** Use `image_path`, `mask_path`, `parent_class` and `empty_mask` from the manifest together with member 1’s split. The mask marks the animal in white. Use the parent class to map those pixels to bird, cat or dog, with a fourth label for background. Review and document the handling of the 13 empty masks.

**Own.** `training/train_segmentation.py` and `src/segmentation.py`. Train a deep learning segmentation model, save it to `checkpoints/segmentation/`, and expose `segment_animal(image_rgb, parent_class)` to return the predicted class mask and an RGB image with black outside the selected animal.

**Hand off and verify.** Members 4 and 5 need the color foreground for recognition. Member 6 needs both outputs. On held-out images check that the mask aligns with the original and that retained foreground pixels keep their original colors. Save training and validation segmentation metrics, such as per-class IoU and mean IoU, sample overlays for all three animals, timing and training screenshots in `reports/segmentation/`.

## Member 3 · Bird detection

**Read.** Use bird images, their `bbox_path` files, dimensions and member 1’s split. The supplied boxes use zero-based inclusive `xmin`, `ymin`, `xmax`, `ymax`. Convert to the detector’s training format when needed.

**Own.** `training/train_bird_detector.py` and `src/bird_detection.py`. Train a deep learning bird detector and save it in `checkpoints/detection/`. Expose `detect_bird(image_rgb)` to return a predicted box, a crop of the original image and a box visualization. Document what the function returns when it detects no bird.

**Hand off and verify.** Give member 4 the crop and member 6 the visualization and detection status. Verify the crop and box agree in the original image coordinates. Save training and validation detection metrics, such as mAP at a stated IoU threshold, examples with predicted boxes, timing and training screenshots in `reports/detection/`.

## Member 4 · Few-shot bird species recognition

**Read.** Use bird species labels and splits from member 1, predicted crops from member 3, and predicted bird foregrounds from member 2. Agree the held-out species list with member 1 before training. For unseen-species rehearsal, keep support images (labeled examples) separate from query images (the ones to identify).

**Own.** `training/train_bird_fewshot.py` (alongside `training/prepare_bird_views.py` and `training/evaluate_bird_fewshot.py`) and `src/bird_recognition.py`. Run training twice, once with detected crops and once with segmented RGB birds. Save separate checkpoints and calibration metadata under `checkpoints/bird_crop/` and `checkpoints/bird_masked/`.

**Hand off and verify.** Give member 6 `recognize_bird(view_rgb, route)` for species prediction (using `BIRD_REFERENCE_DIR` labeled references) and `match_anchor(anchor_rgb, candidates)` to find a matching image or return `No match`. Agree how anchors and candidates receive the same preprocessing. Calibrate H-score `No match` rules on validation examples (N=2, 5, 10, 15), including cases with no correct candidate. Record training and validation recognition accuracies for both routes, compare them on the same held-out queries, and save timing and evidence of both runs in `reports/bird_recognition/`. Select the route with the higher species recognition accuracy on those same validation queries (`crop`, 77.815% vs 76.30%). Write both scores, the selected route, and the calibrated thresholds in `checkpoints/bird_recognition/policy.json` for member 6; summarize them in the report. If the scores tie, document one fixed choice (`crop`) before testing.

## Member 5 · Cat and dog breed recognition

**Read.** Use cat and dog images, breed labels and member 1’s splits. Member 2 supplies the predicted foregrounds. Start the original-image experiment while the segmentation model is being trained.

**Own.** `training/train_pet_breeds.py` and `src/pet_recognition.py`. The proposed approach is standard deep image classification, which the assignment allows alongside few-shot learning. Run one experiment on original images and one on segmented RGB images. Save both models under `checkpoints/pet_original/` and `checkpoints/pet_masked/` with the label mapping needed to decode outputs.

**Hand off and verify.** Give member 6 the segmented-image model and `predict_breed(foreground_rgb, parent_class)`. Verify that a cat prediction returns a cat breed and a dog prediction returns a dog breed. Compare both inputs on the same validation partition and report accuracy separately for cats and dogs, labeled examples, timing and training screenshots in `reports/pet_recognition/`.

## Member 6 · Integration, practical exam scripts and final report

**Read.** Use the inference functions, checkpoints, reference data and label maps from members 1–5. Own `scripts/test_integrated.py`, `scripts/test_unseen_birds.py`, the root `README.md`, `requirements.txt`, and assembly of `reports/final_report.pdf`. Document the exact commands for running each script from the repository root.

**Integrated exam script.** Take a folder of images and route each one using member 1’s model. For a bird, run both detection and segmentation, then recognize the species from each view. For a cat or dog, segment it and predict its breed from the color foreground. Save `results/integrated/<image_id>/prediction.txt` with the parent class on line 1 and the subclass on line 2. Save a predicted mask for every image and a box visualization for each bird. Read `selected_route` from `checkpoints/bird_recognition/policy.json`. For every bird, write the species predicted by that route on line 2. Use that same route throughout the exam run. Save one row for every bird in `results/integrated/bird_predictions.csv`, including when the two predictions agree. Suggested columns are `image_id`, `crop_prediction`, `segmented_prediction`, and `selected_route`. Verify that line 2 matches the selected prediction in the CSV.

**Unseen-bird exam script.** Take one anchor and a folder of N candidate images of previously unseen species. Apply member 4’s comparison function and return the most similar candidate or `No match` according to the calibrated rule. Rehearse both a match and a no-match example.

**Verify.** From a fresh process, load the saved models and run one bird, one cat and one dog through the integrated script. Inspect the text and saved images. Test the unseen-bird script separately. Combine the five evidence folders with end-to-end examples, commands and machine details for the report.

## Handoff order and practical exam evidence

1. Member 1 hands off the splits and labels. Members 2 and 3 train in parallel. Member 5 starts the original-image baseline. Member 4 can check the recognition code on annotated examples. Member 6 can build the exam file reader and output writer using a few sample images.

2. Members 2 and 3 deliver their predictors. Member 4 trains both bird experiments with predicted views. Member 5 trains the segmented pet experiment. Compare runs on the same validation images and record any missing detections or empty predictions.

3. Members 1–5 each deliver their training and inference files, reloadable checkpoints, training screenshots, task metrics and training and testing times. Member 6 runs both scripts and assembles the report. A fresh run on exam-style input is the final handoff check.

## Open questions

None remain for the six-person work plan.
