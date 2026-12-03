# 01 · Data splits and parent classification

**Start with `training/prepare_splits.py`.** Read the dataset manifest, assign image partitions and export the shared splits and label mappings.

## Files you write

| Path | What goes in this file | Who uses it |
| --- | --- | --- |
| `training/prepare_splits.py` | Start here. Read the dataset manifest, assign image partitions and export the shared splits and label mappings. | Members 2–5 read the outputs. Agree on the held-out bird species with member 4 before generating them. |
| `training/train_parent.py` | Read the original images and the shared split, train the three-class classifier, evaluate it, and save the model and evidence. | Member 1 uses the saved model to test the inference file. |
| `src/parent_classifier.py` | Load the saved parent model and apply the same preprocessing. Expose `predict_parent(image_rgb)` returning `Bird`, `Cat`, or `Dog`. | Member 6 calls this once per exam image. |

## Files you read

Read `CVDatasetFall26/dataset_manifest.csv` and `CVDatasetFall26/README.md`. The manifest already supplies the image, mask and bird box paths. Preserve the original files. Use the manifest's `Birds`, `Cats` and `Dogs` labels to map to the three exam labels.

## Files your code produces

| Path | Contents |
| --- | --- |
| `splits/images.csv` | One row per `image_path`, with its training, validation or test assignment. A crop or masked view inherits this assignment. |
| `splits/bird_species.csv` | Record which species are used to train the bird recognizer and which are held out for the unseen-species rehearsal. |
| `splits/labels.json` | Record class names and numeric IDs; map the plural names to singular exam labels inside the inference function. |
| `checkpoints/parent/` | Save the trained parent classifier and any preprocessing or label information required to reload it. |

## Agreed implementation and results

- Use seed 42; shared `images.csv` contains `train`, `val`, `test`. Use the separate `bird_species.csv` to distinguish the 155 base species, 20 validation species and 20 test species. See [shared protocol](../training-protocol.md) for counts and path handling.
- Actual `labels.json` keys: `parent`, `segmentation`, `subclasses`. Map plural dataset labels to singular exam labels inside `predict_parent`, not by renumbering labels.
- Implemented locally: ResNet18 pretrained on ImageNet-1K; RGB 224 x 224; ImageNet normalization; training-only augmentation; weighted cross entropy using train frequencies; Adam, learning rate 0.0001, batch size 32, 10 epochs.
- Select the highest validation accuracy; retain the first checkpoint in a tie. Epoch 4 was selected (99.74% validation); test accuracy 99.81% (2,640/2,645); macro F1 99.50%.
- Inference uses lazy model loading, CPU by default, RGB uint8 NumPy input and a singular string output. Save CPU-compatible `checkpoints/parent/best_model.pth`.
- Training took 1,052.19 seconds and final batched testing 11.30 seconds on AMD RX 6600/DirectML. CPU single-image inference averaged 20.94 ms on a balanced 300-image validation sample, excluding disk I/O and loading. These are measured local results, not expected results for teammates' devices.
- Include `test_metrics.json`, `confusion_matrix.png`, and actual terminal screenshots in addition to the shared evidence convention. Do not retrain just to reproduce an already saved checkpoint.

## Your report evidence

Write your English results section in `reports/parent/section.md` for member 6. Store the evidence in `reports/parent/`. For each run, use `training_screenshot.png` for a screenshot of actual training, `training.png` for metric curves, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

First handoff: send the three split and label files to members 2–5. Second handoff: let member 6 import `predict_parent` and provide its checkpoint.

## Ready for the team when

From a saved model, run one validation image of each parent class. Check image paths for overlap between partitions and record the split percentages, counts, validation accuracy, and labeled prediction examples.

[Back to the team plan](../README.md)
