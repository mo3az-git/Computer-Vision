# 02 · Animal segmentation

**Start with `training/train_segmentation.py`.** Join images and masks, turn binary foreground into bird, cat or dog labels, train the four-class segmentation model, and evaluate it.

## Files you write

| Path | What goes in this file | Who uses it |
| --- | --- | --- |
| `training/train_segmentation.py` | Start here. Join images and masks, turn binary foreground into bird, cat or dog labels, train the four-class segmentation model, and evaluate it. | Member 2 uses the saved model in `src/segmentation.py`. |
| `src/segmentation.py` | Expose `segment_animal(image_rgb, parent_class)`. Return a class mask at the original resolution and an RGB image with the selected animal on black. | Member 4 uses the bird foreground, member 5 uses the pet foreground, and member 6 saves the predicted mask. |

## Files you read

Use `CVDatasetFall26/dataset_manifest.csv`, `splits/images.csv` and `splits/labels.json`. Read the JPG and the matching PNG for all three animals, using `mask_path`, `parent_class` and `empty_mask`. Document how the 13 empty masks are handled.

## Files your code produces

| Path | Contents |
| --- | --- |
| `checkpoints/segmentation/` | Save the segmentation model and its label mapping. The output mask distinguishes background, bird, cat and dog. |

## Your report evidence

Write your English results section in `reports/segmentation/section.md` for member 6. Store the evidence in `reports/segmentation/`. For each run, use `training.png` for a screenshot of actual training, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Give members 4 and 5 one working example of the RGB foreground. Give member 6 the class mask from the same call. The caller can import `src/segmentation.py`; member 2 owns fixes to the mask or resizing logic.

## Ready for the team when

Reload the model and try one held-out bird, cat and dog. Check the mask dimensions, original foreground colors and black background. Include training and validation segmentation metrics, such as class IoU and mean IoU, with example predictions.

[Back to the team plan](../README.md)
