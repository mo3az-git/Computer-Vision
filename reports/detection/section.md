\# Bird Detection and Cropping



\## 1. Overview



This component is responsible for detecting birds in input images, locating them using bounding boxes, and extracting the detected bird region for downstream processing.



The model was implemented using YOLOv8n with a single detection class: `bird`.



\## 2. Dataset



The dataset was divided using the provided predefined splits:



| Split | Images |

|---|---:|

| Training | 7,269 |

| Validation | 2,095 |

| Testing | 2,067 |

| \*\*Total\*\* | \*\*11,431\*\* |



The original dataset bounding boxes use zero-based inclusive coordinates. These coordinates were converted to the YOLO format during preprocessing.



\## 3. Model and Training Configuration



\- Model: YOLOv8n

\- Task: Single-class object detection

\- Image size: 640 × 640

\- Epochs: 50

\- Batch size: 4

\- Optimizer: AdamW

\- Device: NVIDIA Quadro P1000

\- Framework: Ultralytics YOLO

\- Training and validation splits followed the provided dataset manifest.



\## 4. Evaluation Results



\### Validation Results



| Metric | Result |

|---|---:|

| Precision | 0.9905 |

| Recall | 0.9941 |

| mAP@50 | 0.9893 |

| mAP@50-95 | 0.9123 |



\### Independent Test Results



| Metric | Result |

|---|---:|

| Precision | 0.9864 |

| Recall | 0.9918 |

| mAP@50 | 0.9889 |

| mAP@50-95 | 0.9002 |



The independent test split was evaluated separately from training and validation.



\## 5. Inference and Cropping



The inference module is implemented in:



`src/bird\_detection.py`



It exposes the following function:



`detect\_bird(image\_rgb)`



The function returns:



\- `found`: Whether a bird was detected.

\- `bbox`: The detected bounding box in original image coordinates.

\- `crop\_rgb`: The cropped bird region.

\- `visualization\_rgb`: The original image with the predicted bounding box.



When no bird is detected, the function returns:



`(False, None, None, original\_rgb\_copy)`



When multiple detections are available, the highest-confidence valid detection is selected.



The returned crop uses the same inclusive pixel coordinates as the returned bounding box.



\## 6. Results and Evidence



The following evidence is included in the detection report directory:



\- `metrics.csv`: Training and validation metrics across epochs.

\- `Training.png` and `Training2.png`: Training result plots.

\- `validation\_examples.png`: Validation detection examples.

\- `validation/`: Validation curves, confusion matrices, and prediction examples.

\- `test/`: Independent test curves, confusion matrices, and prediction examples.

\- `test\_metrics.json`: Independent test metrics.

\- `timing.csv`: Recorded training and evaluation timing information.

\- `training\_screenshot.png`: Training process screenshot.



\## 7. Model Checkpoint



The best trained model is saved at:



`checkpoints/detection/bird\_yolov8n/weights/best.pt`



The checkpoint is used by the inference module.



\## 8. Integration



The detection module provides the cropped bird image to the segmentation and recognition components. It also provides the bounding box visualization for the integrated pipeline.



The no-detection case is explicitly handled to prevent the full input image from being treated as a detected bird crop.

