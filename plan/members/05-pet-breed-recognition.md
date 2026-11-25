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

## Your report evidence

Write your English results section in `reports/pet_recognition/section.md` for member 6. Store the evidence in `reports/pet_recognition/original/` and `reports/pet_recognition/segmented/`. For each run, use `training.png` for a screenshot of actual training, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Give member 6 the inference function and `checkpoints/pet_masked/`. Report both experiments. Standard deep image classification is the proposed method; the course also permits few-shot recognition.

## Ready for the team when

Reload the exam model, run one segmented cat and one segmented dog, and verify the breed matches the parent category. Report validation accuracy separately for cats and dogs and compare original with segmented inputs.

[Back to the team plan](../README.md)
