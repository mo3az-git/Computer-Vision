# region imports and configurations

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "checkpoints" / "parent" / "best_model.pth"
LABELS_PATH = ROOT / "splits" / "labels.json"

IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cpu")

# endregion

# region load trained model (Lazy loading)

_model = None
_class_names = None

def load_model():

    global _model, _class_names

    if _model is None:

        # load class labels
        with open(LABELS_PATH, "r", encoding="utf-8") as file:
            labels = json.load(file)

        parent_labels = labels["parent"]

        _class_names = sorted(parent_labels, key=parent_labels.get)

        # rebuild model architecture
        model = models.resnet18(weights=None)

        model.fc = nn.Linear(model.fc.in_features, len(_class_names))

        # load trained weights
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        model = model.to(DEVICE)
        model.eval()

        _model = model

    return _model

# endregion

# region parent prediction function

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

output_labels = {
    "Birds": "Bird",
    "Cats": "Cat",
    "Dogs": "Dog"
}

def predict_parent(image_rgb):

    model = load_model()

    # convert NumPy array to PIL image
    image = Image.fromarray(image_rgb).convert("RGB")

    # preprocess the image
    image = eval_transform(image)

    # add batch dimension and move to device
    image = image.unsqueeze(0).to(DEVICE)

    # model inference
    with torch.no_grad():

        outputs = model(image)

        prediction = outputs.cpu().argmax(dim=1).item()

    # convert predicted ID to parent class
    class_name = _class_names[prediction]

    return output_labels[class_name]

# endregion

# region inference testing and performance

if __name__ == "__main__":

    import csv
    import time
    import random

    with open(ROOT / "splits" / "images.csv", "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    rng = random.Random(42)

    SAMPLES_PER_CLASS = 100

    total_correct = 0
    total_samples = 0
    total_time = 0.0

    # measure model loading time
    start_time = time.perf_counter()

    load_model()

    loading_time = time.perf_counter() - start_time

    print(f"Model loading time: {loading_time:.4f}s")

    for class_name in _class_names:

        class_rows = [
            row for row in rows
            if row["split"] == "val"
            and row["parent_class"] == class_name
        ]

        samples = rng.sample(class_rows, SAMPLES_PER_CLASS)

        correct = 0
        class_time = 0.0

        for row in samples:

            image_path = (ROOT / "CVDatasetFall26" / row["image_path"])

            with Image.open(image_path) as img:
                image_rgb = np.array(img.convert("RGB"))

            # measure prediction time
            start_time = time.perf_counter()

            prediction = predict_parent(image_rgb)

            class_time += time.perf_counter() - start_time

            if prediction == output_labels[class_name]:
                correct += 1

        total_correct += correct
        total_samples += len(samples)
        total_time += class_time

        print(f"\nClass: {class_name}")
        print(f"Correct: {correct}/{len(samples)}")
        print(f"Accuracy: {correct / len(samples) * 100:.2f}%")
        print(f"Average time: {class_time / len(samples) * 1000:.2f} ms")

    print("\nOverall inference results:")

    print(f"Total images: {total_samples}")
    print(f"Accuracy: {total_correct / total_samples * 100:.2f}%")
    print(f"Total inference time: {total_time:.4f}s")
    print(f"Average inference time: {total_time / total_samples * 1000:.2f} ms")
    print(f"Throughput: {total_samples / total_time:.2f} images/s")

# endregion
