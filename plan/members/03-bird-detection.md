# 03 · Bird detection and cropping

**Start with `training/train_bird_detector.py`.** Load bird images and bounding boxes, convert the supplied coordinates to the detector’s expected format, train and evaluate the model.

## Files you write

| Path | What goes in this file | Who uses it |
| --- | --- | --- |
| `training/train_bird_detector.py` | Start here. Load bird images and bounding boxes, convert the supplied coordinates to the detector’s expected format, train and evaluate the model. | Member 3 uses its checkpoint in `src/bird_detection.py`. |
| `src/bird_detection.py` | Expose `detect_bird(image_rgb)`. Return the detection status, original-image box, RGB crop and box visualization. Define what the caller receives if no box is found. | Member 4 consumes the crop; member 6 saves the visualization and handles the detection status. |

## Files you read

Read `CVDatasetFall26/Birds/images/`, `CVDatasetFall26/Birds/bboxes/`, `CVDatasetFall26/dataset_manifest.csv` and `splits/images.csv`. Source boxes use zero-based, inclusive `xmin ymin xmax ymax` coordinates.

## Files your code produces

| Path | Contents |
| --- | --- |
| `checkpoints/detection/` | Save the bird detector and its loading settings. |

## Recommended implementation

- Start with YOLOv8n (single class `bird`) if the course permits pretrained detectors. Train only bird rows with `split=train`, select confidence/IoU settings on validation, and evaluate on the independent bird test rows. Do not randomly split the dataset again.
- Convert inclusive annotation endpoints to continuous pixel edges `(xmin, ymin, xmax+1, ymax+1)` before normalized YOLO center/width/height conversion; divide horizontal values by image width and vertical by height. Validate boxes and keep original dimensions. Start with image size 640 and adjust batch size to hardware.
- Record precision, recall, mAP50, mAP50-95 and detection coverage; report the confidence threshold and NMS settings. Save original-coordinate examples and reloadable weights.
- Proposed simple Python return contract: `(found, bbox, crop_rgb, visualization_rgb)`. `found` is bool; `bbox` is an inclusive, clamped integer `(xmin,ymin,xmax,ymax)` in original coordinates; crop is original RGB `image[ymin:ymax+1, xmin:xmax+1]`. Convert detector continuous edges consistently to this convention. Choose the highest-confidence valid bird if multiple are returned; record that policy.
- On no detection return `(False, None, None, original_rgb_copy)`; do not silently substitute a full-image crop. Notify member 4 and member 6 of the final contract and report failed crops.
- See [shared protocol](../training-protocol.md).

## Your report evidence

Write your English results section in `reports/detection/section.md` for member 6. Store the evidence in `reports/detection/`. For each run, use `training_screenshot.png` for a screenshot of actual training, `training.png` for metric curves, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Give member 4 a crop produced by the saved detector. Give member 6 its matching box visualization and the documented no-detection behavior. Member 3 owns the coordinate conversion and crop boundaries.

## Ready for the team when

For a held-out bird, verify the returned crop covers the same pixels as the drawn box. Deliver training and validation detection metrics, such as mAP at a documented IoU threshold, with examples of predicted boxes.

[Back to the team plan](../README.md)
