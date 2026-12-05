import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO


SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "CVDatasetFall26"
SPLITS_PATH = ROOT / "splits" / "images.csv"

YOLO_DATA_PATH = DATASET_PATH / "yolo_detection"
CHECKPOINT_PATH = ROOT / "checkpoints" / "detection"
REPORT_PATH = ROOT / "reports" / "detection"


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def read_split_rows():

    if not SPLITS_PATH.exists():
        raise FileNotFoundError(SPLITS_PATH)

    with SPLITS_PATH.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    rows = [
        row for row in rows
        if row["parent_class"] == "Birds"
        and row["split"] in {"train", "val", "test"}
    ]

    if not rows:
        raise RuntimeError("No bird images found.")

    return rows


def link_or_copy(source, destination):

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        if destination.stat().st_size == source.stat().st_size:
            return

        destination.unlink()

    try:
        destination.hardlink_to(source)

    except OSError:
        shutil.copy2(source, destination)


def convert_bbox(row):

    width = int(row["width_px"])
    height = int(row["height_px"])

    xmin = int(row["xmin"])
    ymin = int(row["ymin"])
    xmax = int(row["xmax"])
    ymax = int(row["ymax"])

    xmin = max(0, min(xmin, width - 1))
    ymin = max(0, min(ymin, height - 1))

    xmax = max(xmin, min(xmax, width - 1))
    ymax = max(ymin, min(ymax, height - 1))

    x1 = xmin
    y1 = ymin
    x2 = xmax + 1
    y2 = ymax + 1

    center_x = ((x1 + x2) / 2) / width
    center_y = ((y1 + y2) / 2) / height

    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height

    return center_x, center_y, box_width, box_height


def prepare_yolo_dataset(rows):

    for split in ("train", "val", "test"):

        (YOLO_DATA_PATH / "images" / split).mkdir(
            parents=True,
            exist_ok=True
        )

        (YOLO_DATA_PATH / "labels" / split).mkdir(
            parents=True,
            exist_ok=True
        )

    split_counts = {
        "train": 0,
        "val": 0,
        "test": 0
    }

    for index, row in enumerate(rows):

        split = row["split"]

        source = DATASET_PATH / row["image_path"]

        if not source.exists():
            raise FileNotFoundError(source)

        unique_name = f"{index:06d}_{source.name}"

        image_destination = (
            YOLO_DATA_PATH / "images" / split / unique_name
        )

        label_destination = (
            YOLO_DATA_PATH
            / "labels"
            / split
            / f"{Path(unique_name).stem}.txt"
        )

        link_or_copy(source, image_destination)

        bbox = convert_bbox(row)

        label_destination.write_text(
            "0 " + " ".join(
                f"{value:.8f}" for value in bbox
            ) + "\n",
            encoding="utf-8"
        )

        split_counts[split] += 1

    yaml_path = YOLO_DATA_PATH / "dataset.yaml"

    yaml_text = (
        f"path: '{YOLO_DATA_PATH.as_posix()}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: bird\n"
    )

    yaml_path.write_text(yaml_text, encoding="utf-8")

    print("\nDataset preparation completed.")

    for split, count in split_counts.items():
        print(f"{split}: {count}")

    return yaml_path, split_counts


def metric_value(metrics, key):

    value = metrics.get(key, 0.0)

    try:
        return float(value)

    except (TypeError, ValueError):
        return 0.0


def save_validation_examples(model, rows):

    validation_rows = [
        row for row in rows
        if row["split"] == "val"
    ]

    if not validation_rows:
        return

    rng = random.Random(SEED)

    selected = rng.sample(
        validation_rows,
        min(12, len(validation_rows))
    )

    columns = 3
    row_count = int(np.ceil(len(selected) / columns))

    figure, axes = plt.subplots(
        row_count,
        columns,
        figsize=(15, 5 * row_count)
    )

    axes = np.array(axes).reshape(-1)

    for axis, row in zip(axes, selected):

        image_path = DATASET_PATH / row["image_path"]

        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            axis.axis("off")
            continue

        image_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB
        )

        prediction = model.predict(
            source=image_bgr,
            imgsz=640,
            conf=0.25,
            iou=0.7,
            verbose=False
        )[0]

        gt_xmin = int(row["xmin"])
        gt_ymin = int(row["ymin"])
        gt_xmax = int(row["xmax"])
        gt_ymax = int(row["ymax"])

        cv2.rectangle(
            image_rgb,
            (gt_xmin, gt_ymin),
            (gt_xmax, gt_ymax),
            (0, 255, 0),
            2
        )

        if prediction.boxes is not None and len(prediction.boxes) > 0:

            confidences = (
                prediction.boxes.conf.detach().cpu().numpy()
            )

            best_index = int(np.argmax(confidences))

            predicted_box = (
                prediction.boxes.xyxy[best_index]
                .detach()
                .cpu()
                .numpy()
            )

            px1, py1, px2, py2 = predicted_box

            cv2.rectangle(
                image_rgb,
                (int(px1), int(py1)),
                (int(px2), int(py2)),
                (255, 0, 0),
                2
            )

            title = (
                f"GT: Green | Prediction: Red "
                f"({confidences[best_index]:.2f})"
            )

        else:
            title = "GT: Green | No prediction"

        axis.imshow(image_rgb)
        axis.set_title(title, fontsize=9)
        axis.axis("off")

    for axis in axes[len(selected):]:
        axis.axis("off")

    figure.tight_layout()

    REPORT_PATH.mkdir(parents=True, exist_ok=True)

    figure.savefig(
        REPORT_PATH / "validation_examples.png",
        dpi=160
    )

    plt.close(figure)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    parser.add_argument("--name", type=str, default="bird_yolov8n")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    set_seed()

    if args.device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    rows = read_split_rows()

    data_yaml, split_counts = prepare_yolo_dataset(rows)

    CHECKPOINT_PATH.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Mode:", "Resume" if args.resume else "New Training")
    print("Image size:", args.imgsz)
    print("Batch size:", args.batch)
    print("Epochs:", args.epochs)

    if args.resume:
        last_weights = (
            CHECKPOINT_PATH
            / args.name
            / "weights"
            / "last.pt"
        )

        if not last_weights.exists():
            raise FileNotFoundError(
                f"Last checkpoint not found: {last_weights}"
            )

        print("Resuming from:", last_weights)
        model = YOLO(str(last_weights))

    else:
        model = YOLO(args.weights)



    train_start = time.perf_counter()

    if args.resume:

        model.train(resume=True)

    else:

        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            seed=SEED,
            project=str(CHECKPOINT_PATH),
            name=args.name,
            exist_ok=True,
            patience=args.patience,
            pretrained=True,
            single_cls=True,
            plots=True,
            deterministic=True
        )

    train_seconds = time.perf_counter() - train_start

    

    run_directory = CHECKPOINT_PATH / args.name

    best_weights = (
        run_directory / "weights" / "best.pt"
    )

    if not best_weights.exists():
        raise FileNotFoundError(best_weights)

    best_model = YOLO(str(best_weights))

    validation_start = time.perf_counter()

    validation_results = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        conf=0.001,
        iou=0.7,
        plots=True,
        project=str(REPORT_PATH),
        name="validation",
        exist_ok=True
    )

    validation_seconds = (
        time.perf_counter() - validation_start
    )

    test_start = time.perf_counter()

    test_results = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        conf=0.001,
        iou=0.7,
        plots=True,
        project=str(REPORT_PATH),
        name="test",
        exist_ok=True
    )

    test_seconds = time.perf_counter() - test_start

    validation_metrics = validation_results.results_dict
    test_metrics = test_results.results_dict

    metrics_output = {
        "model": "YOLOv8n",
        "class_names": ["bird"],
        "image_size": args.imgsz,
        "batch_size": args.batch,
        "epochs_requested": args.epochs,
        "confidence_threshold_for_inference": 0.25,
        "nms_iou_threshold": 0.7,
        "seed": SEED,
        "device": device,
        "split_counts": split_counts,
        "validation": {
            "precision": metric_value(
                validation_metrics,
                "metrics/precision(B)"
            ),
            "recall": metric_value(
                validation_metrics,
                "metrics/recall(B)"
            ),
            "mAP50": metric_value(
                validation_metrics,
                "metrics/mAP50(B)"
            ),
            "mAP50_95": metric_value(
                validation_metrics,
                "metrics/mAP50-95(B)"
            )
        },
        "test": {
            "precision": metric_value(
                test_metrics,
                "metrics/precision(B)"
            ),
            "recall": metric_value(
                test_metrics,
                "metrics/recall(B)"
            ),
            "mAP50": metric_value(
                test_metrics,
                "metrics/mAP50(B)"
            ),
            "mAP50_95": metric_value(
                test_metrics,
                "metrics/mAP50-95(B)"
            )
        },
        "checkpoint": str(best_weights.relative_to(ROOT)),
        "training_seconds": train_seconds,
        "validation_seconds": validation_seconds,
        "test_seconds": test_seconds
    }

    with (
        REPORT_PATH / "test_metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(metrics_output, file, indent=4)

    source_metrics = run_directory / "results.csv"

    if source_metrics.exists():
        shutil.copy2(
            source_metrics,
            REPORT_PATH / "metrics.csv"
        )

    source_curve = run_directory / "results.png"

    if source_curve.exists():
        shutil.copy2(
            source_curve,
            REPORT_PATH / "training.png"
        )

    with (
        REPORT_PATH / "timing.csv"
    ).open("w", encoding="utf-8", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["stage", "seconds"])
        writer.writerow(["training_total", train_seconds])
        writer.writerow(["validation_evaluation", validation_seconds])
        writer.writerow(["test_evaluation", test_seconds])

    save_validation_examples(best_model, rows)

    print("\nValidation results:")

    for key, value in metrics_output["validation"].items():
        print(f"{key}: {value:.4f}")

    print("\nIndependent test results:")

    for key, value in metrics_output["test"].items():
        print(f"{key}: {value:.4f}")

    print("\nBest checkpoint:", best_weights)
    print("Reports:", REPORT_PATH)


if __name__ == "__main__":
    main()