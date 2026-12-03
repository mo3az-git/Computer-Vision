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

## Recommended implementation

- Start with U-Net and a ResNet34 encoder (ImageNet initialization if permitted). Use the shared splits and four output channels. Convert the source mask to integer targets: background 0, bird 1, cat 2, dog 3, using the manifest parent class.
- Start at 256 x 256 and batch size appropriate to GPU memory. Apply paired geometric transformations to image and mask; use nearest-neighbor interpolation for class masks. Apply color augmentation only to the RGB image. Use cross entropy (optionally combined with Dice loss); document weights, preprocessing, and configuration.
- There are 13 annotated empty masks (10 train, 2 val, 1 test in the shared split). Review them; do not silently treat a potentially missing annotation as a valid animal mask. Document any exclusions and their counts; keep the split files unchanged and report full-set inference failures separately.
- Select by validation mIoU; report per-class IoU, mIoU and Dice on the independent test set. State whether background is included and how absent classes are handled.
- `segment_animal(image_rgb, parent_class)` should return `(class_mask, foreground_rgb)`: mask H x W, uint8 IDs 0–3 at original size; foreground H x W x 3, uint8 RGB, computed from original pixels where the predicted class equals the supplied parent ID. Never recolor the foreground with mask palette values. An empty foreground remains black and is recorded as a failure downstream.
- Share a sample call and output shapes before member 4/5 consume the model. See [shared protocol](../training-protocol.md).

## Your report evidence

Write your English results section in `reports/segmentation/section.md` for member 6. Store the evidence in `reports/segmentation/`. For each run, use `training_screenshot.png` for a screenshot of actual training, `training.png` for metric curves, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Give members 4 and 5 one working example of the RGB foreground. Give member 6 the class mask from the same call. The caller can import `src/segmentation.py`; member 2 owns fixes to the mask or resizing logic.

## Ready for the team when

Reload the model and try one held-out bird, cat and dog. Check the mask dimensions, original foreground colors and black background. Include training and validation segmentation metrics, such as class IoU and mean IoU, with example predictions.

[Back to the team plan](../README.md)
