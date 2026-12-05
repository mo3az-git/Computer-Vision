from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT
    / "checkpoints"
    / "detection"
    / "bird_yolov8n"
    / "weights"
    / "best.pt"
)

CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.7

DEVICE = "0" if torch.cuda.is_available() else "cpu"

_model = None


def load_model(model_path=None):

    global _model

    selected_path = (
        Path(model_path)
        if model_path is not None
        else MODEL_PATH
    )

    if _model is None:

        if not selected_path.exists():
            raise FileNotFoundError(
                f"Bird detector checkpoint not found: {selected_path}"
            )

        _model = YOLO(str(selected_path))

    return _model


def detect_bird(image_rgb):

    if not isinstance(image_rgb, np.ndarray):
        raise TypeError("image_rgb must be a NumPy array.")

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            "image_rgb must have shape (height, width, 3)."
        )

    if image_rgb.dtype != np.uint8:
        raise TypeError(
            "image_rgb must use uint8 pixel values."
        )

    height, width = image_rgb.shape[:2]

    original_rgb = image_rgb.copy()

    image_bgr = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2BGR
    )

    model = load_model()

    results = model.predict(
        source=image_bgr,
        conf=CONFIDENCE_THRESHOLD,
        iou=NMS_IOU_THRESHOLD,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return False, None, None, original_rgb

    confidences = (
        result.boxes.conf.detach().cpu().numpy()
    )

    best_index = int(np.argmax(confidences))

    x1, y1, x2, y2 = (
        result.boxes.xyxy[best_index]
        .detach()
        .cpu()
        .numpy()
        .tolist()
    )

    xmin = max(0, min(int(np.floor(x1)), width - 1))
    ymin = max(0, min(int(np.floor(y1)), height - 1))

    xmax = max(
        0,
        min(int(np.ceil(x2)) - 1, width - 1)
    )

    ymax = max(
        0,
        min(int(np.ceil(y2)) - 1, height - 1)
    )

    if xmax < xmin or ymax < ymin:
        return False, None, None, original_rgb

    crop_rgb = original_rgb[
        ymin:ymax + 1,
        xmin:xmax + 1
    ].copy()

    visualization_rgb = original_rgb.copy()

    cv2.rectangle(
        visualization_rgb,
        (xmin, ymin),
        (xmax, ymax),
        (0, 255, 0),
        max(2, round(min(height, width) / 250))
    )

    confidence = float(confidences[best_index])

    label = f"bird {confidence:.2f}"

    cv2.putText(
        visualization_rgb,
        label,
        (xmin, max(20, ymin - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.5, min(height, width) / 800),
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    bbox = (xmin, ymin, xmax, ymax)

    return True, bbox, crop_rgb, visualization_rgb


if __name__ == "__main__":

    import argparse
    from PIL import Image

    parser = argparse.ArgumentParser()

    parser.add_argument("image")
    parser.add_argument(
        "--output",
        default="bird_detection_output.jpg"
    )

    args = parser.parse_args()

    with Image.open(args.image) as image:
        image_rgb = np.asarray(
            image.convert("RGB")
        )

    found, bbox, crop, visualization = detect_bird(image_rgb)

    print("Bird found:", found)
    print("Bounding box:", bbox)

    if found:
        Image.fromarray(crop).save("bird_crop.png")

    Image.fromarray(visualization).save(args.output)

    print("Visualization saved:", args.output)