"""Train the bird few-shot recognizers (member 4): Siamese ResNet18 trained from scratch.

Two models are trained with an identical recipe on the same base-species training images:
  * route "crop"      - predicted bird crops (member 3 detector)
  * route "segmented" - predicted RGB foregrounds on black (member 2 segmenter)

Objective : squared-Euclidean triplet loss on L2-normalised 128-d embeddings
Mining    : online distance-weighted negative sampling inside class-balanced batches
Optimiser : AdamW (lr 3e-4, weight decay 0.01), MultiStepLR(10, 15; gamma 0.5), 20 epochs
Selection : best mean open-set accuracy over fixed 5-way 1-shot / 5-shot validation episodes
            (20 unseen validation species; threshold calibrated on those episodes only)

No pretrained weights are used. The prepared views come from notebooks/bird_recognition/01-prepare-bird-views.ipynb
(layout: <views-root>/<route>/manifest.csv and the view images). Support gallery, threshold calibration, test
evaluation and policy export are done in notebooks/bird_recognition/03-evaluate-bird-fewshot.ipynb.

Example:
    python training/train_bird_fewshot.py --views-root /path/to/prepared_bird_views --output-dir runs/bird_recognition
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bird_model import SiameseNetwork  # noqa: E402  (shared with inference)

SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SHOT_OPTIONS = [1, 5]


def build_transforms(image_size):
    train = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.85, 1.05),
                                interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evaluation = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evaluation


class BirdDataset(Dataset):
    """Training images grouped by species for class-balanced sampling."""

    def __init__(self, rows, views_root, transform):
        self.rows = rows.reset_index(drop=True)
        self.views_root = views_root
        self.transform = transform
        self.labels, self.species = pd.factorize(self.rows["subclass"])
        self.species_indices = {}
        for index, label in enumerate(self.labels):
            self.species_indices.setdefault(int(label), []).append(index)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.views_root / self.rows.iloc[index]["view_path"]) as image:
            return self.transform(image.convert("RGB")), int(self.labels[index])


class BalancedBatchSampler:
    """Each batch holds `species_per_batch` species with `images_per_species` images each."""

    def __init__(self, dataset, species_per_batch, images_per_species):
        self.groups = dataset.species_indices
        self.species = list(self.groups)
        self.species_per_batch = species_per_batch
        self.images_per_species = images_per_species
        batch_size = species_per_batch * images_per_species
        self.steps = (3 * len(dataset) + batch_size - 1) // batch_size

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            batch = []
            for label in random.sample(self.species, self.species_per_batch):
                batch.extend(random.sample(self.groups[label], self.images_per_species))
            yield batch


class EvaluationDataset(Dataset):
    def __init__(self, rows, views_root, transform):
        self.rows = rows
        self.views_root = views_root
        self.transform = transform
        self.indices = rows.index[rows["view_valid"]].tolist()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row_index = self.indices[index]
        with Image.open(self.views_root / self.rows.loc[row_index, "view_path"]) as image:
            return self.transform(image.convert("RGB")), row_index


def triplet_loss(anchor, positive, negative, margin):
    """Squared Euclidean triplet loss."""
    positive_distance = ((anchor - positive) ** 2).sum(dim=1)
    negative_distance = ((anchor - negative) ** 2).sum(dim=1)
    return F.relu(positive_distance - negative_distance + margin).mean()


@torch.no_grad()
def mine_triplets(embeddings, labels):
    """All valid (anchor, positive) pairs; the negative is drawn with distance-weighted sampling."""
    dimension = embeddings.shape[1]
    distances = torch.cdist(embeddings.float(), embeddings.float())
    same_class = labels[:, None] == labels[None, :]
    positive_mask = same_class.clone()
    positive_mask.fill_diagonal_(False)
    negative_mask = ~same_class
    anchor_indices, positive_indices = torch.where(positive_mask)

    d = distances.clamp(min=0.5, max=1.999)
    log_weights = ((2.0 - dimension) * torch.log(d)
                   - ((dimension - 3.0) / 2.0) * torch.log1p(-d.square() / 4.0))
    valid_negatives = negative_mask & (distances < 1.4)
    log_weights = log_weights.masked_fill(~valid_negatives, float("-inf"))

    # Fall back to uniform sampling over all negatives when an anchor has no suitable one.
    fallback = torch.zeros_like(log_weights).masked_fill(~negative_mask, float("-inf"))
    log_weights = torch.where(valid_negatives.any(dim=1, keepdim=True), log_weights, fallback)

    probabilities = torch.softmax(log_weights, dim=1)
    negative_indices = torch.multinomial(probabilities[anchor_indices], num_samples=1).squeeze(1)
    return anchor_indices, positive_indices, negative_indices


def generate_episodes(rows, n_way, n_query, n_episodes):
    """Fixed, seeded 5-way episodes: support/query from n_way species + unknown queries from other species."""
    rng = random.Random(SEED)
    species_indices = {s: g.index.tolist() for s, g in rows.groupby("subclass")}
    species = list(species_indices)
    episodes = []
    for _ in range(n_episodes):
        selected = rng.sample(species, n_way)
        support, queries, unknown = [], [], []
        for name in selected:
            samples = rng.sample(species_indices[name], max(SHOT_OPTIONS) + n_query)
            support.append(samples[:max(SHOT_OPTIONS)])
            queries.append(samples[max(SHOT_OPTIONS):])
        remaining = [s for s in species if s not in selected]
        for name in rng.sample(remaining, n_way):
            unknown.extend(rng.sample(species_indices[name], n_query))
        episodes.append({"support": np.array(support), "queries": np.array(queries),
                         "unknown": np.array(unknown)})
    return episodes


@torch.no_grad()
def extract_embeddings(model, rows, views_root, transform, device, batch_size, embedding_size, num_workers):
    model.eval()
    loader = DataLoader(EvaluationDataset(rows, views_root, transform), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")
    embeddings = np.full((len(rows), embedding_size), np.nan, dtype=np.float32)
    for images, indices in loader:
        embeddings[indices.numpy()] = model(images.to(device)).cpu().numpy()
    return embeddings  # rows without a valid view stay NaN and count as failures


def evaluate_episodes(embeddings, episodes, shot, n_way, n_query):
    known_scores, known_correct, unknown_scores = [], [], []
    for episode in episodes:
        support = embeddings[episode["support"][:, :shot]]
        queries = embeddings[episode["queries"].flatten()]
        unknown = embeddings[episode["unknown"]]
        labels = np.repeat(np.arange(n_way), n_query)
        if not np.isfinite(support).all():  # failed support view: count the whole episode as failures
            known_scores.extend([np.nan] * len(queries))
            known_correct.extend([False] * len(queries))
            unknown_scores.extend([np.nan] * len(unknown))
            continue
        prototypes = support.mean(axis=1)
        prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
        similarities = queries @ prototypes.T
        scores = similarities.max(axis=1)
        known_scores.extend(scores)
        known_correct.extend((similarities.argmax(axis=1) == labels) & np.isfinite(scores))
        unknown_scores.extend((unknown @ prototypes.T).max(axis=1))
    return np.array(known_scores), np.array(known_correct), np.array(unknown_scores)


def calibrate_threshold(known_scores, known_correct, unknown_scores):
    """Cosine threshold maximising open accuracy = mean(known recognition, unknown rejection)."""
    best, best_accuracy = None, -1
    closed_accuracy = known_correct.mean()
    for threshold in np.linspace(-1, 1, 2001):
        known_recognition = (known_correct & (known_scores >= threshold)).mean()
        unknown_rejection = (unknown_scores < threshold).mean()
        open_accuracy = (known_recognition + unknown_rejection) / 2
        if open_accuracy >= best_accuracy:
            best_accuracy = open_accuracy
            best = {"threshold": float(threshold), "closed_accuracy": float(closed_accuracy * 100),
                    "known_recognition": float(known_recognition * 100),
                    "unknown_rejection": float(unknown_rejection * 100),
                    "open_accuracy": float(open_accuracy * 100)}
    return best


def evaluate_model(model, rows, episodes, args, views_root, eval_transform, device):
    embeddings = extract_embeddings(model, rows, views_root, eval_transform, device,
                                    args.eval_batch_size, args.embedding_size, args.num_workers)
    results = {}
    for shot in SHOT_OPTIONS:
        results[shot] = calibrate_threshold(*evaluate_episodes(embeddings, episodes, shot, args.n_way, args.n_query))
    return results


def train_one_epoch(model, loader, optimizer, scaler, device, use_amp, margin):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    start = time.time()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.amp.autocast(device.type, enabled=use_amp):
            embeddings = model(images)
        embeddings = F.normalize(embeddings.float(), p=2, dim=1)
        a, p, n = mine_triplets(embeddings, labels)
        anchor, positive, negative = embeddings[a], embeddings[p], embeddings[n]
        loss = triplet_loss(anchor, positive, negative, margin)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            dp = ((anchor - positive) ** 2).sum(dim=1)
            dn = ((anchor - negative) ** 2).sum(dim=1)
            correct += (dp + margin <= dn).sum().item()
        total_loss += loss.item() * len(a)
        total += len(a)
    return {"loss": total_loss / total, "margin_accuracy": 100 * correct / total,
            "seconds": time.time() - start}


def train_route(route, args, device):
    views_root = Path(args.views_root)
    manifest = pd.read_csv(views_root / route / "manifest.csv")
    train_rows = manifest[(manifest["species_split"] == "base") & (manifest["split"] == "train")
                          & manifest["view_valid"]].reset_index(drop=True)
    val_rows = manifest[(manifest["species_split"] == "val") & (manifest["split"] == "val")].reset_index(drop=True)
    print(f"[{route}] train images={len(train_rows)} species={train_rows['subclass'].nunique()} | "
          f"val images={len(val_rows)} species={val_rows['subclass'].nunique()}")

    # identical seeding for both routes so they are compared under the same conditions
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train_transform, eval_transform = build_transforms(args.image_size)
    dataset = BirdDataset(train_rows, views_root, train_transform)
    sampler = BalancedBatchSampler(dataset, args.species_per_batch, args.images_per_species)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers,
                        persistent_workers=args.num_workers > 0, pin_memory=device.type == "cuda")
    episodes = generate_episodes(val_rows, args.n_way, args.n_query, args.n_episodes)

    model = SiameseNetwork(args.embedding_size).to(device)  # random init: no pretrained weights
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_milestones, gamma=0.5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    route_path = Path(args.output_dir) / route
    route_path.mkdir(parents=True, exist_ok=True)
    history, best_accuracy = [], -1.0
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_results = train_one_epoch(model, loader, optimizer, scaler, device, use_amp, args.margin)
        val_results = evaluate_model(model, val_rows, episodes, args, views_root, eval_transform, device)
        mean_open = float(np.mean([val_results[s]["open_accuracy"] for s in SHOT_OPTIONS]))
        record = {"epoch": epoch, "learning_rate": lr, **train_results, "mean_open_accuracy": mean_open}
        for shot in SHOT_OPTIONS:
            for key, value in val_results[shot].items():
                record[f"{shot}_shot_{key}"] = value
        print(f"[{route}] epoch {epoch}/{args.epochs} loss={train_results['loss']:.4f} "
              f"margin_acc={train_results['margin_accuracy']:.2f}% mean_open={mean_open:.2f}%")
        if mean_open > best_accuracy:
            best_accuracy = mean_open
            torch.save(model.state_dict(), route_path / "best_model.pth")
            (route_path / "best_results.json").write_text(json.dumps(
                {"epoch": epoch, "mean_open_accuracy": mean_open, "validation": val_results}, indent=4))
        history.append(record)
        pd.DataFrame(history).to_csv(route_path / "metrics.csv", index=False)
        scheduler.step()
    return json.loads((route_path / "best_results.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--views-root", required=True, help="folder with crop/ and segmented/ view manifests")
    parser.add_argument("--output-dir", default="runs/bird_recognition")
    parser.add_argument("--routes", nargs="+", default=["crop", "segmented"], choices=["crop", "segmented"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--embedding-size", type=int, default=128)
    parser.add_argument("--species-per-batch", type=int, default=24)
    parser.add_argument("--images-per-species", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[10, 15])
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--n-way", type=int, default=5)
    parser.add_argument("--n-query", type=int, default=5)
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="default: cuda if available, otherwise cpu")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("PyTorch:", torch.__version__, "| device:", device)

    comparison = []
    for route in args.routes:
        best = train_route(route, args, device)
        comparison.append({"route": route, "best_epoch": best["epoch"],
                           "1_shot_closed": best["validation"]["1"]["closed_accuracy"],
                           "5_shot_closed": best["validation"]["5"]["closed_accuracy"],
                           "1_shot_open": best["validation"]["1"]["open_accuracy"],
                           "5_shot_open": best["validation"]["5"]["open_accuracy"],
                           "mean_open": best["mean_open_accuracy"]})
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(Path(args.output_dir) / "route_comparison.csv", index=False)
    print(comparison.to_string(index=False))
    print("Selected route (highest validation mean open accuracy):",
          comparison.loc[comparison["mean_open"].idxmax(), "route"])


if __name__ == "__main__":
    main()
