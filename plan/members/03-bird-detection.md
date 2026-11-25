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

## Your report evidence

Write your English results section in `reports/detection/section.md` for member 6. Store the evidence in `reports/detection/`. For each run, use `training.png` for a screenshot of actual training, `metrics.csv` for training and validation measurements, `timing.csv` for training and testing times, and `validation_examples.png` for labeled examples. Include extra screenshots when one image does not cover the evidence.

## Handoff

Give member 4 a crop produced by the saved detector. Give member 6 its matching box visualization and the documented no-detection behavior. Member 3 owns the coordinate conversion and crop boundaries.

## Ready for the team when

For a held-out bird, verify the returned crop covers the same pixels as the drawn box. Deliver training and validation detection metrics, such as mAP at a documented IoU threshold, with examples of predicted boxes.

[Back to the team plan](../README.md)
