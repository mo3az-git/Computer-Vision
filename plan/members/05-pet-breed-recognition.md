# 05 · Cat and dog breed recognition

**Start with `training/train_pet_breeds.py`.** Train and evaluate the original-image baseline. Run the same experiment again on the predicted color foregrounds after member 2 delivers the segmentation model.

## Files you write

| Path | What goes in this file | Who uses it |
| --- | --- | --- |
| `training/train_pet_breeds.py` | Start here with the original JPGs. Train and evaluate the original-image baseline. Run the same experiment again on the predicted color foregrounds after member 2 delivers the segmentation model. | Save and compare both checkpoints on the same validation images. |
| `src/pet_recognition.py` | Expose `predict_breed(foreground_rgb, parent_class)`. Load the segmented-image model, apply its preprocessing and decode a breed compatible with the supplied parent class. | Member 6 calls this function for a cat or dog after calling member 2’s segmentation function. |

## Files you read

Read cat and dog rows from `CVDatasetFall26/dataset_manifest.csv`, `splits/images.csv` and `splits/labels.json`. Import `segment_animal` from `src/segmentation.py` for the second experiment. The dataset includes 9 cat breeds and 21 dog breeds.

## Files your code produces

| Path | Contents |
| --- | --- |
| `checkpoints/pet_original/` | Save the model trained on original images and its breed mapping. |
| `checkpoints/pet_masked/` | Save the model trained on segmented images and its matching breed mapping. This is the exam checkpoint. |

## Recommended implementation

- Start with ImageNet-pretrained EfficientNet-B0, 224 x 224 RGB input and the appropriate pretrained normalization, if permitted. Use the same architecture, initial weights/configuration and shared train/val/test image IDs for the original and predicted-foreground experiments.
- Either train separate 9-class cat and 21-class dog heads/models or a joint model with an explicit parent-constrained output. Document the choice and preserve the breed labels from `labels.json`. Use cross entropy and training-only augmentation; use validation for model selection.
- Start the original-image baseline now. Ground-truth masks may help develop the second pipeline, but its required final evaluation uses predicted RGB foregrounds from member 2. Keep the original-image ID, preserve RGB colors, and record empty predicted masks as failures. Do not discard failed examples to inflate the comparison.
- Report accuracy and macro F1 separately for cats and dogs, and compare both routes on the same validation and independent test image IDs. Report timing and segmentation failure coverage. Save both models and their breed decoder; use the segmented model for the exam.
- `predict_breed(foreground_rgb, parent_class)` accepts uint8 RGB and singular `Cat` or `Dog`, returns a breed name compatible with the parent. See [shared protocol](../training-protocol.md).

## Your report evidence

Write your English results section in `reports/pet_recognition/section.md` for member 6. Store the evidence in `reports/pet_recognition/original/` and `reports/pet_recognition/segmented/`. For each run, use `training_screenshot.png` for a screenshot of actual training, `training.png` for metric curves, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Give member 6 the inference function and `checkpoints/pet_masked/`. Report both experiments. Standard deep image classification is the proposed method; the course also permits few-shot recognition.

## Ready for the team when

Reload the exam model, run one segmented cat and one segmented dog, and verify the breed matches the parent category. Report validation accuracy separately for cats and dogs and compare original with segmented inputs.

[Back to the team plan](../README.md)
