"""Part E: train breed classifiers on original or segmented photos, then test both once.

    python training/train_pet_breeds.py fit original
    python training/train_pet_breeds.py fit segmented
    python training/train_pet_breeds.py test
"""

import argparse
from collections import Counter, namedtuple
import csv
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import segmentation  # noqa: E402
from src.pet_recognition import (  # noqa: E402
    IMAGE_SIZE, MEAN, PRETRAINED, STD, build_model, decode, image_transform, load_checkpoint,
)

DATASET = ROOT / "CVDatasetFall26"
SPLITS = ROOT / "splits"
REPORTS = ROOT / "reports" / "pet_recognition"
FOREGROUND_CACHE = ROOT / ".pet_breed_cache" / "foregrounds"
ROUTES = {"original": "pet_original", "segmented": "pet_masked"}
PARENTS = {"Cats": "Cat", "Dogs": "Dog"}
SEED = 42
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

Sample = namedtuple("Sample", "image_id path parent label")
Result = namedtuple("Result", "index target predicted empty")


def load_split():
    """Read the breed names and the shared cat/dog split. Cat breeds take the first label IDs."""
    subclasses = json.loads((SPLITS / "labels.json").read_text(encoding="utf-8"))["subclasses"]
    breeds, first_label = {}, {}
    for csv_parent, parent in PARENTS.items():
        ids = subclasses[csv_parent]
        first_label[parent] = sum(len(names) for names in breeds.values())
        breeds[parent] = sorted(ids, key=ids.get)

    splits = {"train": [], "val": [], "test": []}
    with (SPLITS / "images.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            parent = PARENTS.get(row["parent_class"])
            if parent:
                label = first_label[parent] + subclasses[row["parent_class"]][row["subclass"]]
                splits[row["split"]].append(Sample(row["image_path"], DATASET / row["image_path"], parent, label))
    return breeds, splits


def prepare_foregrounds(samples, device):
    """Run the Part B segmenter once per photo and save the foreground (animal pixels on black)."""
    start, generated = time.perf_counter(), 0
    views = {}
    for count, sample in enumerate(samples, 1):
        path = FOREGROUND_CACHE / Path(sample.image_id).with_suffix(".png")
        if not path.exists():
            if generated == 0:
                segmentation.load_model(device=str(device))
            with Image.open(sample.path) as photo:
                rgb = np.asarray(photo.convert("RGB"))
            _, foreground = segmentation.segment_animal(rgb, sample.parent)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Save under a temporary name first so an interrupted run never leaves half a file behind.
            partial = path.with_suffix(".partial.png")
            Image.fromarray(foreground).save(partial)
            partial.replace(path)
            generated += 1
        views[sample.image_id] = path
        if count % 500 == 0 or count == len(samples):
            print(f"Foregrounds {count}/{len(samples)} | generated {generated} | reused {count - generated}", flush=True)
    seconds = time.perf_counter() - start
    return views, {"seconds": seconds, "generated": generated, "reused": len(samples) - generated}


def input_views(route, samples, device):
    if route == "original":
        return {s.image_id: s.path for s in samples}, {"seconds": 0.0, "generated": 0, "reused": 0}
    return prepare_foregrounds(samples, device)


class PetImages(Dataset):
    def __init__(self, samples, views, transform):
        self.samples, self.views, self.transform = samples, views, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(self.views[sample.image_id]) as image:
            image = image.convert("RGB")
        empty = not np.asarray(image).any()  # the segmenter found no animal pixels
        return self.transform(image), sample.label, sample.parent == "Dog", empty, index


def make_loader(samples, views, batch_size, training=False):
    dataset = PetImages(samples, views, image_transform(training))
    generator = torch.Generator().manual_seed(SEED) if training else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, generator=generator,
                      num_workers=2, persistent_workers=True)


def run_epoch(model, loader, device, cat_count, optimizer=None):
    """One pass over a split. Only trains when an optimizer is given."""
    loss_function = nn.CrossEntropyLoss()
    loss_total, loss_images, results = 0.0, 0, []
    start = time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels, is_dog, empty, index in loader:
            images, labels, is_dog = images.to(device), labels.to(device), is_dog.to(device)
            scores = model(images)
            # Empty foregrounds give the model nothing to learn from; they still count as wrong answers.
            usable = ~empty.to(device)
            if usable.any():
                loss = loss_function(scores[usable], labels[usable])
                if optimizer is not None:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                loss_total += loss.item() * int(usable.sum())
                loss_images += int(usable.sum())
            predicted = decode(scores, is_dog, cat_count)
            results += map(Result, index.tolist(), labels.tolist(), predicted.tolist(), empty.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return results, loss_total / max(loss_images, 1), time.perf_counter() - start


def score(results, samples, breeds):
    """Accuracy and macro F1 for cats and dogs separately. Empty foregrounds count as wrong."""
    cat_count = len(breeds["Cat"])
    labels = {"Cat": range(cat_count), "Dog": range(cat_count, cat_count + len(breeds["Dog"]))}
    scores = {}
    for parent, parent_labels in labels.items():
        group = [r for r in results if samples[r.index].parent == parent]
        actual = Counter(r.target for r in group)
        guessed = Counter(r.predicted for r in group if not r.empty)
        correct = Counter(r.target for r in group if not r.empty and r.predicted == r.target)
        f1 = [2 * correct[k] / max(1, actual[k] + guessed[k]) for k in parent_labels]
        scores[parent] = {
            "images": len(group), "correct": sum(correct.values()),
            "empty_foregrounds": sum(r.empty for r in group),
            "accuracy": sum(correct.values()) / len(group), "macro_f1": sum(f1) / len(f1),
        }
    return scores


def pick_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device("cuda:0" if requested == "cuda" else "cpu")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_timing(report_dir, stages):
    """Keep one row per stage; a later fit or test run replaces its own rows."""
    path = report_dir / "timing.csv"
    rows = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            rows = {row["stage"]: row["seconds"] for row in csv.DictReader(file)}
    rows.update({stage: f"{seconds:.2f}" for stage, seconds in stages.items()})
    write_csv(path, [{"stage": stage, "seconds": seconds} for stage, seconds in rows.items()])


def plot_history(path, history, route):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4), layout="constrained")
    loss_axes, score_axes = figure.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    for split in ("train", "val"):
        loss_axes.plot(epochs, [row[f"{split}_loss"] for row in history], "o-", label=split)
    for animal in ("cat", "dog"):
        score_axes.plot(epochs, [row[f"val_{animal}_accuracy"] for row in history], "o-", label=f"{animal} accuracy")
        score_axes.plot(epochs, [row[f"val_{animal}_macro_f1"] for row in history], "--", marker=".",
                        label=f"{animal} macro F1")
    loss_axes.set_title("Cross-entropy loss")
    score_axes.set_title("Validation scores")
    score_axes.set_ylim(0, 1.04)
    for axes in (loss_axes, score_axes):
        axes.set_xlabel("Epoch")
        axes.legend(fontsize=8)
    figure.suptitle(f"Pet breed recognition: {route}")
    figure.savefig(path, dpi=140)


def plot_examples(path, results, samples, views, breeds):
    """Four evenly spaced validation photos per animal; both routes show the same photos."""
    from matplotlib.figure import Figure

    names = breeds["Cat"] + breeds["Dog"]
    figure = Figure(figsize=(12, 7), layout="constrained")
    for row_axes, parent in zip(figure.subplots(2, 4), ("Cat", "Dog")):
        group = [r for r in results if samples[r.index].parent == parent]
        for position, axes in enumerate(row_axes):
            shown = group[position * len(group) // len(row_axes)]
            with Image.open(views[samples[shown.index].image_id]) as image:
                axes.imshow(image.convert("RGB"))
            guess = "Empty foreground" if shown.empty else names[shown.predicted]
            axes.set_title(f"True: {names[shown.target]}\nPred: {guess}", fontsize=9)
            axes.axis("off")
    figure.suptitle("Validation examples")
    figure.savefig(path, dpi=140)


def fit(args):
    started = time.perf_counter()
    device = pick_device(args.device)
    breeds, splits = load_split()
    train_set, val_set = splits["train"], splits["val"]
    cat_count = len(breeds["Cat"])
    baseline_dir = ROOT / "checkpoints" / ROUTES[args.route]
    checkpoint_dir = baseline_dir / "finetuned"
    report_dir = REPORTS / args.route / "finetuned"

    #checkpoint_dir, report_dir = ROOT / "checkpoints" / ROUTES[args.route], REPORTS / args.route
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.route} | {device} | train {len(train_set)} | val {len(val_set)}", flush=True)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(SEED)  # both routes start from the same breed layer
    model, saved_breeds = load_checkpoint(baseline_dir/"best_model.pth")
    if(saved_breeds != breeds):
        raise ValueError("Checkpoint breed order does not match the data set!")
    model.features[7:].requires_grad_(True)

    views, preparation = input_views(args.route, train_set + val_set, device)
    torch.manual_seed(SEED)  # the segmenter must not change the shuffle and flip order
    model.to(device)
    #optimizer = torch.optim.AdamW(model.classifier[1].parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    optimizer = torch.optim.AdamW([{"params": model.features[7:].parameters(), "lr": 1e-4}, {"params": model.classifier[1].parameters(), "lr": 5e-4},], weight_decay = WEIGHT_DECAY)
    train_loader = make_loader(train_set, views, args.batch_size, training=True)
    val_loader = make_loader(val_set, views, args.batch_size)

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        train_results, train_loss, train_seconds = run_epoch(model, train_loader, device, cat_count, optimizer)
        val_results, val_loss, val_seconds = run_epoch(model, val_loader, device, cat_count)
        train_scores, val_scores = score(train_results, train_set, breeds), score(val_results, val_set, breeds)
        # Pick the epoch by the average of cat and dog macro F1 on validation; the test split is never used.
        val_score = (val_scores["Cat"]["macro_f1"] + val_scores["Dog"]["macro_f1"]) / 2
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_score": val_score}
        for split, scores in (("train", train_scores), ("val", val_scores)):
            for parent, values in scores.items():
                row[f"{split}_{parent.lower()}_accuracy"] = values["accuracy"]
                row[f"{split}_{parent.lower()}_macro_f1"] = values["macro_f1"]
        row.update(train_seconds=train_seconds, val_seconds=val_seconds)
        history.append(row)
        write_csv(report_dir / "metrics.csv", history)

        saved = best is None or val_score > best["val_score"]
        if saved:
            best = {"epoch": epoch, "val_score": val_score, "train": train_scores, "val": val_scores,
                    "results": val_results}
            state = {name: value.cpu() for name, value in model.state_dict().items()}
            torch.save({"route": args.route, "breeds": breeds, "epoch": epoch, "model_state_dict": state},
                       checkpoint_dir / "best_model.pth")
        print(f"{args.route} epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | "
              f"val cat accuracy {val_scores['Cat']['accuracy']:.2%} | val dog accuracy {val_scores['Dog']['accuracy']:.2%} | "
              f"val score {val_score:.4f} | train {train_seconds:.2f}s / val {val_seconds:.2f}s"
              f"{' | saved best' if saved else ''}", flush=True)

    plot_history(report_dir / "training.png", history, args.route)
    plot_examples(report_dir / "validation_examples.png", best["results"], val_set, views, breeds)
    config = {
        "route": args.route,
        "architecture": "EfficientNet-B0 with stages 7 and 8 and the classification head fine-tuned",
        "pretrained_weights": str(PRETRAINED),
        "preprocessing": {"size": list(IMAGE_SIZE), "resize": "bilinear, whole image", "mean": MEAN, "std": STD,
                          "training_augmentation": "random horizontal flip"},
        "breeds": breeds,
        "training": {"seed": SEED, "epochs": args.epochs, "batch_size": args.batch_size, "loss": "cross-entropy",
                     "optimizer": "AdamW", "learning_rates": {"backbone": 1e-4, "head": 5e-4}, "weight_decay": WEIGHT_DECAY},
        "selection": "highest mean of cat and dog macro F1 on validation",
        "best_epoch": best["epoch"],
        "train_scores": best["train"],
        "validation_scores": best["val"],
        "split_counts": {name: dict(Counter(s.parent for s in rows)) for name, rows in splits.items()},
        "foregrounds": preparation if args.route == "segmented" else None,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "device": str(device),
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
    }
    (checkpoint_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    write_timing(report_dir, {
        "foreground preparation (train + val)": preparation["seconds"],
        "training (all epochs)": sum(row["train_seconds"] for row in history),
        "validation (all epochs)": sum(row["val_seconds"] for row in history),
        "full fit": time.perf_counter() - started,
    })
    print(f"Finished {args.route}: best epoch {best['epoch']}; checkpoint "
          f"{(checkpoint_dir / 'best_model.pth').relative_to(ROOT)}", flush=True)


def test(args):
    device = pick_device(args.device)
    breeds, splits = load_split()
    test_set = splits["test"]
    cat_count = len(breeds["Cat"])
    print(f"test | {device} | {len(test_set)} images", flush=True)
    for route, folder in ROUTES.items():
        model, _ = load_checkpoint(ROOT / "checkpoints" / folder / "finetuned" / "best_model.pth")
        views, preparation = input_views(route, test_set, device)
        loader = make_loader(test_set, views, args.batch_size)
        results, _, seconds = run_epoch(model.to(device), loader, device, cat_count)
        scores = score(results, test_set, breeds)
        report_dir = REPORTS / route / "finetuned"
        report = {"route": route, "device": str(device), "batch_size": args.batch_size, "scores": scores,
                  "foregrounds": preparation if route == "segmented" else None,
                  "test_evaluation_seconds": seconds}
        (report_dir / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        write_timing(report_dir, {"foreground preparation (test)": preparation["seconds"],
                                  "test evaluation": seconds})
        print(f"{route} test | cat accuracy {scores['Cat']['accuracy']:.2%}, macro F1 {scores['Cat']['macro_f1']:.2%} | "
              f"dog accuracy {scores['Dog']['accuracy']:.2%}, macro F1 {scores['Dog']['macro_f1']:.2%} | "
              f"{seconds:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit", help="train one route and keep the best validation epoch")
    fit_parser.add_argument("route", choices=ROUTES)
    fit_parser.add_argument("--epochs", type=int, default=8)
    test_parser = commands.add_parser("test", help="score both saved models on the test split")
    for command in (fit_parser, test_parser):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
