# region imports and configurations

import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import (classification_report,confusion_matrix,ConfusionMatrixDisplay)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RUN_TRAINING = False

ROOT = Path(__file__).resolve().parent.parent

SPLITS_PATH = ROOT / "splits"
CHECKPOINT_PATH = ROOT / "checkpoints" / "parent"
REPORT_PATH = ROOT / "reports" / "parent"
DATASET_PATH = ROOT / "CVDatasetFall26"
CHECKPOINT_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")

else:
    try:

        import torch_directml
        if torch_directml.is_available():
            DEVICE = torch_directml.device()
        else:
            DEVICE = torch.device("cpu")

    except ImportError:
        DEVICE = torch.device("cpu")

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0001
NUM_CLASSES = 3

print("Device:", DEVICE)

# endregion

# region load dataset splits and labels

with open(SPLITS_PATH / "images.csv", "r", encoding="utf-8") as file:
    images = list(csv.DictReader(file))

with open(SPLITS_PATH / "labels.json", "r", encoding="utf-8") as file:
    labels = json.load(file)

parent_labels = labels["parent"]

train_images = []
val_images = []
test_images = []

for row in images:

    if row["split"] == "train":
        train_images.append(row)

    elif row["split"] == "val":
        val_images.append(row)

    elif row["split"] == "test":
        test_images.append(row)

print("\nDataset splits:")
print("Train:", len(train_images))
print("Validation:", len(val_images))
print("Test:", len(test_images))
print("Parent labels:", parent_labels)

# endregion

# region image preprocessing and augmentation

# ImageNet normalization values
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Training preprocessing and augmentation
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness = 0.2,
        contrast = 0.2,
        saturation = 0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# Validation and testing preprocessing
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# endregion

# region custom dataset class (parent classification)

class ParentDataset(Dataset):

    def __init__(self, images, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        row = self.images[index]

        image_path = DATASET_PATH / row["image_path"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        label = parent_labels[row["parent_class"]]

        image = self.transform(image)

        return image, label

# create datasets
train_dataset = ParentDataset(train_images, train_transform)
val_dataset = ParentDataset(val_images, eval_transform)
test_dataset = ParentDataset(test_images, eval_transform)

# endregion

# region dataLoaders (batch preparation)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nDataLoaders:")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

# endregion

# region build ResNet18 model (Transfer learning)

weights = models.ResNet18_Weights.DEFAULT if RUN_TRAINING else None

model = models.resnet18(weights=weights)

num_features = model.fc.in_features

model.fc = nn.Linear(num_features, NUM_CLASSES)

model = model.to(DEVICE)

print("\nModel: ResNet18")
print("Input features:", num_features)
print("Output classes:", NUM_CLASSES)
print("Model device:", next(model.parameters()).device)

# endregion

# region Loss function and optimizer

# calculate class frequencies
class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

for row in train_images:
    label = parent_labels[row["parent_class"]]
    class_counts[label] += 1

# calculate balanced class weights
class_weights = len(train_images) / (NUM_CLASSES * class_counts)

class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

# weighted loss function
criterion = nn.CrossEntropyLoss(weight=class_weights)

# optimizer
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, foreach=False)

print("\nClass counts:", class_counts)
print("Class weights:", class_weights.cpu())
print("Loss function: Weighted CrossEntropyLoss")
print("Optimizer: Adam")

# endregion

# region Training and validation loops

class_weights_cpu = class_weights.cpu()

def run_epoch(loader, training, max_batches=None):

    model.train(training)

    total_loss = 0.0
    total_weight = 0.0
    total_correct = 0
    total_samples = 0

    with torch.set_grad_enabled(training):

        for batch_index, (images, labels) in enumerate(loader):

            # calculate batch weight
            batch_weight = class_weights_cpu[labels].sum().item()

            # move data to device
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # reset gradients
            if training:
                optimizer.zero_grad()

            # forward propagation
            outputs = model(images)

            # calculate loss
            loss = criterion(outputs, labels)

            # backward propagation and weight update
            if training:
                loss.backward()
                optimizer.step()

            # calculate predictions
            predictions = outputs.detach().cpu().argmax(dim=1)

            # accumulate statistics
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            total_correct += (
                predictions == labels.cpu()
            ).sum().item()

            total_samples += labels.size(0)

            # print training progress
            if training and (batch_index + 1) % 25 == 0:

                print(
                    f"Batch [{batch_index + 1}/{len(loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

            if max_batches is not None:
                if batch_index + 1 >= max_batches:
                    break

    epoch_loss = total_loss / total_weight
    epoch_accuracy = (total_correct / total_samples) * 100

    return epoch_loss, epoch_accuracy

# endregion

# region full training and checkpoint saving

best_model_path = CHECKPOINT_PATH / "best_model.pth"

if RUN_TRAINING:

    best_val_acc = -1.0

    total_train_time = 0.0
    total_val_time = 0.0

    with (
        open(REPORT_PATH / "metrics.csv", "w", newline="") as metrics_file,
        open(REPORT_PATH / "timing.csv", "w", newline="") as timing_file
    ):

        metrics_writer = csv.writer(metrics_file)
        timing_writer = csv.writer(timing_file)

        metrics_writer.writerow([
            "epoch", "train_loss", "train_accuracy",
            "val_loss", "val_accuracy"
        ])

        timing_writer.writerow([
            "epoch", "train_seconds", "val_seconds"
        ])

        for epoch in range(EPOCHS):

            print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

            # training
            start_time = time.perf_counter()

            train_loss, train_acc = run_epoch(
                train_loader,
                training=True
            )

            train_time = time.perf_counter() - start_time

            # validation
            start_time = time.perf_counter()

            val_loss, val_acc = run_epoch(
                val_loader,
                training=False
            )

            val_time = time.perf_counter() - start_time

            total_train_time += train_time
            total_val_time += val_time

            # save metrics
            metrics_writer.writerow([
                epoch + 1, train_loss, train_acc,
                val_loss, val_acc
            ])

            # save execution times
            timing_writer.writerow([
                epoch + 1, train_time, val_time
            ])

            metrics_file.flush()
            timing_file.flush()

            # print epoch results
            print(f"Train loss: {train_loss:.4f}")
            print(f"Train accuracy: {train_acc:.2f}%")

            print(f"Val loss: {val_loss:.4f}")
            print(f"Val accuracy: {val_acc:.2f}%")

            print(f"Training time: {train_time:.2f}s")
            print(f"Validation time: {val_time:.2f}s")

            # save best model
            if val_acc > best_val_acc:

                best_val_acc = val_acc

                state_dict = {
                    name: param.detach().cpu()
                    for name, param in model.state_dict().items()
                }

                torch.save(state_dict, best_model_path)

                print("Best model saved.")

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Total training time: {total_train_time:.2f}s")
    print(f"Total validation time: {total_val_time:.2f}s")

# endregion

# region Final testing and evaluation

model.load_state_dict(torch.load(best_model_path,map_location="cpu",weights_only=True))

model.eval()

class_names = sorted(parent_labels, key=parent_labels.get)

all_predictions = []
all_labels = []

start_time = time.perf_counter()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.cpu().argmax(dim=1)

        all_predictions.extend(predictions.tolist())
        all_labels.extend(labels.tolist())

test_time = time.perf_counter() - start_time

all_predictions = np.array(all_predictions)
all_labels = np.array(all_labels)

test_accuracy = np.mean(all_predictions == all_labels) * 100

print("\nFinal test results:")
print(f"Test accuracy: {test_accuracy:.2f}%")

print(f"Testing time: {test_time:.2f}s")

print("\nClassification report:")

print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    digits=4,
    zero_division=0
))

# save test metrics
test_metrics = {
    "test_accuracy": float(test_accuracy),
    "test_seconds": test_time,
    "confusion_matrix": confusion_matrix(all_labels, all_predictions, labels=list(range(NUM_CLASSES))).tolist(),
    "device": str(DEVICE),
    "classification_report": classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
}

metrics_name = "test_metrics.json" if RUN_TRAINING else "reevaluation_metrics.json"

with open(REPORT_PATH / metrics_name, "w", encoding="utf-8") as file:
    json.dump(test_metrics, file, indent=4)

print(f"Saved {metrics_name}.")

# endregion

# region Report visualization

if __package__:
    from .generate_parent_report import generate_reports
else:
    from generate_parent_report import generate_reports

# Use the original recorded results when running evaluation only.
# The new measurements are saved separately above.
generate_reports()

# endregion
