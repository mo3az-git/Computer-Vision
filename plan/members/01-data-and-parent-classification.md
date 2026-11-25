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
| `splits/images.csv` | One row per `image_path`, with its training or validation assignment. A crop or masked view inherits this assignment. |
| `splits/bird_species.csv` | Record which species are used to train the bird recognizer and which are held out for the unseen-species rehearsal. |
| `splits/labels.json` | Record class names and numeric IDs; include the mapping to the exam labels. |
| `checkpoints/parent/` | Save the trained parent classifier and any preprocessing or label information required to reload it. |

## Your report evidence

Write your English results section in `reports/parent/section.md` for member 6. Store the evidence in `reports/parent/`. For each run, use `training.png` for a screenshot of actual training, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

First handoff: send the three split and label files to members 2–5. Second handoff: let member 6 import `predict_parent` and provide its checkpoint.

## Ready for the team when

From a saved model, run one validation image of each parent class. Check image paths for overlap between partitions and record the split percentages, counts, validation accuracy, and labeled prediction examples.

[Back to the team plan](../README.md)
