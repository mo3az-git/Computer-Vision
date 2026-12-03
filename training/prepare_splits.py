# region imports and project paths

import csv
import json
import random
from pathlib import Path
from collections import defaultdict, Counter

SEED = 42
random.seed(SEED)

ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT / "CVDatasetFall26"
MANIFEST_PATH = DATASET_PATH / "dataset_manifest.csv"

SPLITS_PATH = ROOT / "splits"
SPLITS_PATH.mkdir(exist_ok=True)

# endregion

# region dataset loading and validation

with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    images = list(reader)

print("Total images:", len(images))

image_paths = set()
parent_counts = Counter()
subclasses = defaultdict(set)

for row in images:
    image_path = row["image_path"]
    parent = row["parent_class"]
    subclass = row["subclass"]

    if image_path in image_paths:
        raise ValueError(f"Duplicate image: {image_path}")

    image_paths.add(image_path)
    parent_counts[parent] += 1
    subclasses[parent].add(subclass)

for parent in parent_counts:
    print(f"{parent}: {parent_counts[parent]} images, "
          f"{len(subclasses[parent])} subclasses")

# endregion

# region Bird species-level split (Few-shot learning)

bird_species = sorted(subclasses["Birds"])
random.shuffle(bird_species)

base_species = bird_species[:155]
val_species = bird_species[155:175]
test_species = bird_species[175:]

species_split = {}

for species in base_species:
    species_split[species] = "base"

for species in val_species:
    species_split[species] = "val"

for species in test_species:
    species_split[species] = "test"

print("\nBird species split:")
print("Base:", len(base_species))
print("validation:", len(val_species))
print("test:", len(test_species))

# endregion

# region image-level split (All models)

groups = defaultdict(list)

for row in images:
    parent = row["parent_class"]
    subclass = row["subclass"]

    groups[(parent, subclass)].append(row)

for (parent, subclass), rows in groups.items():

    if parent == "Birds":
        category = species_split[subclass]

        if category in ("val", "test"):
            for row in rows:
                row["split"] = category

            continue

    rows.sort(key=lambda row: row["image_path"])
    random.shuffle(rows)

    n = len(rows)

    train_end = round(n * 0.8)
    val_end = train_end + round(n * 0.1)

    for row in rows[:train_end]:
        row["split"] = "train"

    for row in rows[train_end:val_end]:
        row["split"] = "val"

    for row in rows[val_end:]:
        row["split"] = "test"

split_counts = Counter(row["split"] for row in images)

print("\nImage split:")

for split in ("train", "val", "test"):
    count = split_counts[split]
    percentage = count / len(images) * 100

    print(f"{split}: {count} images ({percentage:.2f}%)")

# endregion

# region generate label mappings

parent_labels = {
    "Birds": 0,
    "Cats": 1,
    "Dogs": 2
}

segmentation_labels = {
    "Background": 0,
    "Birds": 1,
    "Cats": 2,
    "Dogs": 3
}

subclass_labels = {}

for parent in sorted(subclasses):
    subclass_labels[parent] = {}

    for i, subclass in enumerate(sorted(subclasses[parent])):
        subclass_labels[parent][subclass] = i

labels = {
    "parent": parent_labels,
    "segmentation": segmentation_labels,
    "subclasses": subclass_labels
}

print("\nParent labels:", parent_labels)
print("Segmentation labels:", segmentation_labels)

for parent in subclass_labels:
    print(f"{parent}: {len(subclass_labels[parent])} labels")

# endregion

# region data leakage checks and split statistics

train_paths = set()
val_paths = set()
test_paths = set()

for row in images:
    if row["split"] == "train":
        train_paths.add(row["image_path"])

    elif row["split"] == "val":
        val_paths.add(row["image_path"])

    elif row["split"] == "test":
        test_paths.add(row["image_path"])


assert not train_paths.intersection(val_paths)
assert not train_paths.intersection(test_paths)
assert not val_paths.intersection(test_paths)

assert len(train_paths | val_paths | test_paths) == len(images)


# verify bird species separation
for row in images:
    if row["parent_class"] == "Birds":
        category = species_split[row["subclass"]]

        if category in ("val", "test"):
            assert row["split"] == category


# print statistics per parent class
statistics = Counter(
    (row["parent_class"], row["split"])
    for row in images
)

print("\nStatistics per parent class:")

for parent in sorted(subclasses):
    print(f"\n{parent}:")

    for split in ("train", "val", "test"):
        print(f"  {split}: {statistics[(parent, split)]}")


print("\nAll validation checks passed.")
print("No image path overlap detected.")
print("Bird species separation verified.")

# endregion

# region save output files

# Save image splits
with open(SPLITS_PATH / "images.csv", "w",
          encoding="utf-8", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=images[0].keys())

    writer.writeheader()
    writer.writerows(images)


# Save bird species splits
with open(SPLITS_PATH / "bird_species.csv", "w",
          encoding="utf-8", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["subclass", "species_split"])

    for species in sorted(species_split):
        writer.writerow([species, species_split[species]])


# Save label mappings
with open(SPLITS_PATH / "labels.json", "w",
          encoding="utf-8") as file:

    json.dump(labels, file, indent=4)


print("\nOutput files saved successfully.")

# endregion
