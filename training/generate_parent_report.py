"""Generate evidence from saved metrics and the trained parent classifier."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "reports" / "parent"
CLASS_NAMES = ["Birds", "Cats", "Dogs"]


def plot_training_curves():
    with (REPORT_PATH / "metrics.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, ylabel in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy (%)")):
        for split, label in (("train", "Training"), ("val", "Validation")):
            ax.plot(epochs, [float(row[f"{split}_{metric}"]) for row in rows], marker="o", label=label)
        ax.set(title=f"Training and validation {metric}", xlabel="Epoch", ylabel=ylabel, xticks=epochs)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_PATH / "training.png", dpi=160)
    plt.close(fig)


def recover_confusion_matrix(report):
    # For three classes, use the saved supports, precision and recall to
    # reconstruct a matrix only when the integer solution is unique.
    support = np.array([int(report[name]["support"]) for name in CLASS_NAMES])
    diagonal = np.array([round(report[name]["recall"] * n) for name, n in zip(CLASS_NAMES, support)])
    if any(report[name]["precision"] <= 0 for name in CLASS_NAMES):
        raise ValueError("Cannot recover predicted counts from zero precision.")
    predicted = np.array([round(tp / report[name]["precision"]) for name, tp in zip(CLASS_NAMES, diagonal)])
    r, c = support - diagonal, predicted - diagonal
    solutions = []
    for x in range(int(r[0]) + 1):
        y = r[0] - x
        z = c[2] - y
        w = r[1] - z
        u = c[0] - w
        v = r[2] - u
        matrix = np.array([[diagonal[0], x, y], [w, diagonal[1], z], [u, v, diagonal[2]]])
        if np.all(matrix >= 0) and np.array_equal(matrix.sum(axis=0), predicted) and np.array_equal(matrix.sum(axis=1), support):
            solutions.append(matrix)
    if len(solutions) != 1:
        raise ValueError("Confusion matrix is not uniquely recoverable; rerun evaluation.")
    return solutions[0]


def plot_confusion_matrix(matrix):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Parent classification - independent test set")
    fig.tight_layout()
    fig.savefig(REPORT_PATH / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def plot_validation_examples():
    sys.path.insert(0, str(ROOT))
    from src.parent_classifier import predict_parent
    with (ROOT / "splits" / "images.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    rng = random.Random(42)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    evidence = []
    for class_name, row_axes in zip(CLASS_NAMES, axes):
        samples = rng.sample([r for r in rows if r["split"] == "val" and r["parent_class"] == class_name], 3)
        for ax, row in zip(row_axes, samples):
            with Image.open(ROOT / "CVDatasetFall26" / row["image_path"]) as img:
                image = np.array(img.convert("RGB"))
            prediction = predict_parent(image)
            actual = class_name[:-1]
            evidence.append((row["image_path"], actual, prediction))
            ax.imshow(image)
            ax.set_title(f"Actual: {actual}\nPredicted: {prediction}", color="green" if prediction == actual else "red")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(REPORT_PATH / "validation_examples.png", dpi=160)
    plt.close(fig)
    with (REPORT_PATH / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "actual", "predicted"])
        writer.writerows(evidence)


def generate_reports(metrics_only=False):
    with (REPORT_PATH / "test_metrics.json").open(encoding="utf-8") as file:
        test = json.load(file)
    if "confusion_matrix" in test:
        matrix = np.array(test["confusion_matrix"], dtype=int)
    else:
        matrix = recover_confusion_matrix(test["classification_report"])
    if int(matrix.trace()) != round(matrix.sum() * test["test_accuracy"] / 100):
        raise ValueError("Recovered matrix disagrees with test accuracy.")
    plot_training_curves()
    plot_confusion_matrix(matrix)
    print("Saved training.png and confusion_matrix.png from original recorded metrics.")
    if not metrics_only:
        plot_validation_examples()
        print("Saved validation_examples.png from actual model predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-only", action="store_true", help="Generate charts without loading images or model.")
    args = parser.parse_args()
    generate_reports(metrics_only=args.metrics_only)


if __name__ == "__main__":
    main()
