# region imports and configuration

"""Train the bird few-shot recognizers (member 4): Siamese ResNet18 trained from scratch.

Two independent models are trained with an identical recipe on all valid base-species images:
  * route "crop"      - predicted bird crops (member 3 detector)
  * route "segmented" - predicted RGB foregrounds on black (member 2 segmenter)

Objective : squared-Euclidean triplet loss (margin 0.3) on L2-normalised 128-d embeddings
Mining    : two-stage online distance-weighted negative sampling (< 1.1, < 1.4, uniform fallback)
Sampling  : balanced batches (24 species x 6 images) with persistent per-species shuffled queues
Optimiser : AdamW (lr 3e-4, weight decay 0.01), MultiStepLR(15, 25; gamma 0.5), 30 epochs
Selection : best mean open-set accuracy over fixed 5-way 1-shot / 5-shot common validation episodes
            (20 unseen validation species; thresholds calibrated on those episodes only)

No pretrained weights are used. Prepared views come from training/prepare_bird_views.py or
notebooks/bird_recognition/01-prepare-bird-views.ipynb. Final unseen-species test evaluation and
anchor calibration are performed in training/evaluate_bird_fewshot.py (or notebook 03).

Example:
    python training/train_bird_fewshot.py --views-root prepared_bird_views --output-dir runs/bird_recognition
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bird_model import SiameseNetwork  # noqa: E402  (shared with inference)

SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SHOT_OPTIONS = [1, 5]
REPORT_THRESHOLDS = np.round(np.arange(0.50, 0.951, 0.05), 2)

# endregion

# region dataset loading and preprocessing


def build_transforms(image_size):

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=10,
            translate=(0.05, 0.05),
            scale=(0.85, 1.05),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.1,
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    return train_transform, eval_transform


def load_route_rows(views_root, route):

    manifest = pd.read_csv(views_root / route / "manifest.csv")
    valid_base = (manifest["species_split"] == "base") & manifest["view_valid"]

    return manifest.loc[valid_base].reset_index(drop=True)


def common_validation_rows(views_root):

    crop = pd.read_csv(views_root / "crop" / "manifest.csv")
    segmented = pd.read_csv(views_root / "segmented" / "manifest.csv")

    keys = ["image_path", "subclass", "species_split", "split"]
    assert crop[keys].equals(segmented[keys]), "Manifest alignment mismatch between crop and segmented"

    is_val = (crop["species_split"] == "val") & (crop["split"] == "val")
    common = is_val & crop["view_valid"] & segmented["view_valid"]

    return {
        "crop": crop.loc[common].reset_index(drop=True),
        "segmented": segmented.loc[common].reset_index(drop=True),
    }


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

        image_path = self.views_root / self.rows.iloc[index]["view_path"]

        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))

        return tensor, int(self.labels[index])


class BalancedBatchSampler:
    """Balanced batches with persistent per-species shuffled queues (no duplicate images in a batch)."""

    def __init__(self, dataset, species_per_batch, images_per_species, seed=SEED):

        self.groups = dataset.species_indices
        self.species = list(self.groups)
        self.species_per_batch = species_per_batch
        self.images_per_species = images_per_species

        assert len(self.species) >= species_per_batch
        assert min(map(len, self.groups.values())) >= images_per_species

        self.rng = random.Random(seed)
        self.queues = {}

        for label in self.species:
            self.queues[label] = []

        batch_size = species_per_batch * images_per_species
        self.steps = (3 * len(dataset) + batch_size - 1) // batch_size

    def __len__(self):

        return self.steps

    def __iter__(self):

        for _ in range(self.steps):
            batch = []
            sampled_labels = self.rng.sample(self.species, self.species_per_batch)

            for label in sampled_labels:
                queue = self.queues[label]
                selected = []

                while len(selected) < self.images_per_species:
                    if not queue:
                        fresh = self.groups[label].copy()
                        self.rng.shuffle(fresh)
                        already = set(selected)

                        unseen = [item for item in fresh if item not in already]
                        deferred = [item for item in fresh if item in already]
                        queue.extend(unseen + deferred)

                    take = min(self.images_per_species - len(selected), len(queue))
                    selected.extend(queue[:take])
                    del queue[:take]

                assert len(set(selected)) == self.images_per_species
                batch.extend(selected)

            yield batch


class EvaluationDataset(Dataset):

    def __init__(self, rows, views_root, transform):

        assert rows["view_valid"].all()
        self.rows = rows.reset_index(drop=True)
        self.views_root = views_root
        self.transform = transform

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        image_path = self.views_root / self.rows.iloc[index]["view_path"]

        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))

        return tensor, index

# endregion

# region triplet loss and negative mining


def triplet_loss(anchor, positive, negative, margin):
    """Squared Euclidean triplet loss."""

    positive_distance = ((anchor - positive) ** 2).sum(dim=1)
    negative_distance = ((anchor - negative) ** 2).sum(dim=1)

    loss = F.relu(positive_distance - negative_distance + margin)

    return loss.mean()


@torch.no_grad()
def mine_triplets(embeddings, labels, primary_dist=1.1, secondary_dist=1.4):
    """All valid (anchor, positive) pairs with two-stage distance-weighted negative sampling."""

    dimension = embeddings.shape[1]
    distances = torch.cdist(embeddings.float(), embeddings.float())

    same_class = labels[:, None] == labels[None, :]
    positive_mask = same_class.clone()
    positive_mask.fill_diagonal_(False)
    negative_mask = ~same_class

    anchor_indices, positive_indices = torch.where(positive_mask)

    # Distance-weighted sampling on the unit hypersphere
    d = distances.clamp(min=0.5, max=1.999)
    log_weights = (
        (2.0 - dimension) * torch.log(d)
        - ((dimension - 3.0) / 2.0) * torch.log1p(-d.square() / 4.0)
    )

    primary = negative_mask & (distances < primary_dist)
    secondary = negative_mask & (distances < secondary_dist)

    has_primary = primary.any(dim=1, keepdim=True)
    has_secondary = secondary.any(dim=1, keepdim=True)
    valid_negatives = torch.where(has_primary, primary, secondary)

    stage_counts = torch.stack([
        has_primary.sum(),
        (~has_primary & has_secondary).sum(),
        (~has_secondary).sum(),
    ])

    log_weights = log_weights.masked_fill(~valid_negatives, float("-inf"))
    fallback = torch.zeros_like(log_weights).masked_fill(~negative_mask, float("-inf"))

    log_weights = torch.where(
        valid_negatives.any(dim=1, keepdim=True),
        log_weights,
        fallback
    )

    probabilities = torch.softmax(log_weights, dim=1)
    negative_indices = torch.multinomial(
        probabilities[anchor_indices],
        num_samples=1
    ).squeeze(1)

    return anchor_indices, positive_indices, negative_indices, stage_counts

# endregion

# region episodic evaluation and threshold calibration


def generate_episodes(rows, n_way, n_query, n_episodes, seed=SEED):
    """Fixed, seeded 5-way episodes: support/query from n_way species + unknown queries from other species."""

    rng = random.Random(seed)
    species_indices = {}

    for species_name, group in rows.groupby("subclass"):
        species_indices[species_name] = group.index.tolist()

    species = list(species_indices)
    max_shot = max(SHOT_OPTIONS)
    episodes = []

    for _ in range(n_episodes):
        selected = rng.sample(species, n_way)
        support = []
        queries = []
        unknown = []

        for name in selected:
            samples = rng.sample(species_indices[name], max_shot + n_query)
            support.append(samples[:max_shot])
            queries.append(samples[max_shot:])

        remaining = [name for name in species if name not in selected]

        for name in rng.sample(remaining, n_way):
            unknown.extend(rng.sample(species_indices[name], n_query))

        episodes.append({
            "support": np.array(support),
            "queries": np.array(queries),
            "unknown": np.array(unknown),
        })

    return episodes


@torch.no_grad()
def extract_embeddings(model, loader, device, embedding_size):

    model.eval()

    embeddings = np.empty((len(loader.dataset), embedding_size), dtype=np.float32)
    seen = np.zeros(len(loader.dataset), dtype=bool)

    for images, indices in loader:
        features = model(images.to(device, non_blocking=True)).float().cpu().numpy()
        index_array = indices.numpy()
        embeddings[index_array] = features
        seen[index_array] = True

    if not seen.all() or not np.isfinite(embeddings).all():
        raise RuntimeError("Missing or non-finite model embeddings; check numerical stability.")

    return embeddings


def evaluate_episodes(embeddings, episodes, shot, n_way, n_query):

    known_scores = []
    known_correct = []
    unknown_scores = []

    for episode in episodes:
        support = embeddings[episode["support"][:, :shot]]
        queries = embeddings[episode["queries"].flatten()]
        unknown = embeddings[episode["unknown"]]
        labels = np.repeat(np.arange(n_way), n_query)

        prototypes = support.mean(axis=1)
        norms = np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
        prototypes = prototypes / norms

        similarities = queries @ prototypes.T
        predictions = similarities.argmax(axis=1)
        scores = similarities.max(axis=1)

        correct = (predictions == labels) & np.isfinite(scores)

        known_scores.extend(scores)
        known_correct.extend(correct)
        unknown_scores.extend((unknown @ prototypes.T).max(axis=1))

    return (
        np.array(known_scores),
        np.array(known_correct),
        np.array(unknown_scores),
    )


def calibrate_threshold(known_scores, known_correct, unknown_scores):
    """2,001-step sorted cosine sweep returning best open-accuracy result, best H-score threshold, and curve."""

    thresholds = np.linspace(-1, 1, 2001)
    closed_accuracy = float(known_correct.mean() * 100)

    correct_scores = np.sort(known_scores[known_correct])
    sorted_unknown = np.sort(unknown_scores)

    known = (
        (len(correct_scores) - np.searchsorted(correct_scores, thresholds, side="left"))
        / len(known_scores)
        * 100
    )
    unknown = np.searchsorted(sorted_unknown, thresholds, side="left") / len(unknown_scores) * 100
    open_acc = (known + unknown) / 2

    h_score = np.divide(
        2 * known * unknown,
        known + unknown,
        out=np.zeros_like(open_acc),
        where=(known + unknown) > 0,
    )

    best_open = int(np.flatnonzero(np.isclose(open_acc, open_acc.max(), rtol=0, atol=1e-10))[-1])
    best_h = int(np.flatnonzero(np.isclose(h_score, h_score.max(), rtol=0, atol=1e-10))[-1])

    curve = pd.DataFrame({
        "threshold": thresholds,
        "known_recognition": known,
        "unknown_rejection": unknown,
        "open_accuracy": open_acc,
        "h_score": h_score,
    })

    binary_labels = np.r_[np.ones(len(known_scores)), np.zeros(len(unknown_scores))]
    all_scores = np.r_[known_scores, unknown_scores]
    auc = roc_auc_score(binary_labels, all_scores)

    result = {
        "threshold": float(thresholds[best_open]),
        "closed_accuracy": closed_accuracy,
        "known_recognition": float(known[best_open]),
        "unknown_rejection": float(unknown[best_open]),
        "open_accuracy": float(open_acc[best_open]),
        "roc_auc": float(auc),
    }

    return result, float(thresholds[best_h]), curve


def evaluate_model(model, loader, episodes, device, embedding_size, n_way, n_query):

    embeddings = extract_embeddings(model, loader, device, embedding_size)

    results = {}
    h_thresholds = {}
    curves = {}
    scores_by_shot = {}

    for shot in SHOT_OPTIONS:
        scores, correct, unknown = evaluate_episodes(
            embeddings,
            episodes,
            shot,
            n_way,
            n_query
        )
        results[shot], h_thresholds[shot], curves[shot] = calibrate_threshold(
            scores,
            correct,
            unknown
        )
        scores_by_shot[shot] = (scores, correct, unknown)

    return results, h_thresholds, curves, scores_by_shot

# endregion

# region training loop


def train_one_epoch(model, loader, optimizer, scaler, device, use_amp, margin, primary_dist, secondary_dist):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0
    stage_totals = torch.zeros(3, dtype=torch.long, device=device)
    start = time.time()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device.type, enabled=use_amp):
            embeddings = model(images)

        embeddings = F.normalize(embeddings.float(), p=2, dim=1)

        a, p, n, stages = mine_triplets(
            embeddings,
            labels,
            primary_dist,
            secondary_dist
        )

        anchor = embeddings[a]
        positive = embeddings[p]
        negative = embeddings[n]

        loss = triplet_loss(anchor, positive, negative, margin)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            dp = ((anchor - positive) ** 2).sum(dim=1)
            dn = ((anchor - negative) ** 2).sum(dim=1)
            correct += (dp + margin <= dn).sum().item()
            stage_totals += stages

        total_loss += loss.item() * len(a)
        total += len(a)

    rates = (stage_totals.float() / stage_totals.sum() * 100).cpu().tolist()

    return {
        "loss": total_loss / total,
        "margin_accuracy": 100 * correct / total,
        "seconds": time.time() - start,
        "primary_negative_pct": rates[0],
        "secondary_negative_pct": rates[1],
        "uniform_fallback_pct": rates[2],
    }


def train_route(route, args, device):

    views_root = Path(args.views_root)
    train_rows = load_route_rows(views_root, route)
    val_rows = common_validation_rows(views_root)[route]

    print(
        f"[{route}] train images={len(train_rows)} species={train_rows['subclass'].nunique()} | "
        f"common val images={len(val_rows)} species={val_rows['subclass'].nunique()}"
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_transform, eval_transform = build_transforms(args.image_size)
    dataset = BirdDataset(train_rows, views_root, train_transform)
    sampler = BalancedBatchSampler(
        dataset,
        args.species_per_batch,
        args.images_per_species,
        seed=args.seed
    )

    pin_memory = device.type == "cuda"
    persistent = args.num_workers > 0

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        persistent_workers=persistent,
        pin_memory=pin_memory,
    )

    episodes = generate_episodes(
        val_rows,
        args.n_way,
        args.n_query,
        args.n_episodes,
        seed=args.seed
    )

    val_loader = DataLoader(
        EvaluationDataset(val_rows, views_root, eval_transform),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=persistent,
        pin_memory=pin_memory,
    )

    model = SiameseNetwork(args.embedding_size).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.lr_milestones,
        gamma=args.lr_gamma
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    route_path = Path(args.output_dir) / route
    route_path.mkdir(parents=True, exist_ok=True)

    history = []
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_results = train_one_epoch(
            model,
            loader,
            optimizer,
            scaler,
            device,
            use_amp,
            args.margin,
            args.primary_neg_dist,
            args.secondary_neg_dist,
        )

        val_results, h_thresholds, curves, scores_by_shot = evaluate_model(
            model,
            val_loader,
            episodes,
            device,
            args.embedding_size,
            args.n_way,
            args.n_query,
        )

        mean_open = float(
            np.mean([val_results[shot]["open_accuracy"] for shot in SHOT_OPTIONS])
        )

        record = {
            "epoch": epoch,
            "learning_rate": lr,
            **train_results,
            "mean_open_accuracy": mean_open,
        }

        for shot in SHOT_OPTIONS:
            for key, value in val_results[shot].items():
                record[f"{shot}_shot_{key}"] = value

            curve = curves[shot].copy()
            curve.insert(0, "epoch", epoch)
            curve.insert(1, "shot", shot)
            curve.to_csv(
                route_path / f"threshold_curve_{shot}_shot.csv",
                mode="a" if epoch > 1 else "w",
                header=(epoch == 1),
                index=False,
            )

            indices = np.rint((REPORT_THRESHOLDS + 1) * 1000).astype(int)
            fixed = curve.iloc[indices].copy()
            fixed["threshold"] = REPORT_THRESHOLDS
            fixed.to_csv(
                route_path / f"fixed_thresholds_{shot}_shot.csv",
                mode="a" if epoch > 1 else "w",
                header=(epoch == 1),
                index=False,
            )

            known, correct, unknown = scores_by_shot[shot]
            np.savez_compressed(
                route_path / f"scores_epoch_{epoch:02d}_{shot}_shot.npz",
                known_scores=known,
                known_correct=correct,
                unknown_scores=unknown,
            )

        record["epoch_seconds"] = time.time() - epoch_start

        print(
            f"[{route}] epoch {epoch}/{args.epochs} loss={train_results['loss']:.4f} "
            f"margin_acc={train_results['margin_accuracy']:.2f}% mean_open={mean_open:.2f}% "
            f"time={record['epoch_seconds']:.1f}s"
        )

        if mean_open > best_accuracy:
            best_accuracy = mean_open

            cpu_state = {}
            for key, tensor in model.state_dict().items():
                cpu_state[key] = tensor.detach().cpu()

            torch.save(cpu_state, route_path / "best_model.pth")

            best_payload = {
                "epoch": epoch,
                "mean_open_accuracy": mean_open,
                "validation": val_results,
            }
            (route_path / "best_results.json").write_text(
                json.dumps(best_payload, indent=4),
                encoding="utf-8"
            )

            thresholds_payload = {
                "criterion": "h_score",
                "thresholds": {str(shot): h_thresholds[shot] for shot in SHOT_OPTIONS},
            }
            (route_path / "thresholds.json").write_text(
                json.dumps(thresholds_payload, indent=2),
                encoding="utf-8"
            )

        history.append(record)
        pd.DataFrame(history).to_csv(route_path / "metrics.csv", index=False)
        scheduler.step()

    return json.loads((route_path / "best_results.json").read_text(encoding="utf-8"))

# endregion

# region main entry point


def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--views-root",
        required=True,
        help="folder with crop/ and segmented/ view manifests"
    )
    parser.add_argument("--output-dir", default="runs/bird_recognition")
    parser.add_argument(
        "--routes",
        nargs="+",
        default=["crop", "segmented"],
        choices=["crop", "segmented"]
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--embedding-size", type=int, default=128)
    parser.add_argument("--species-per-batch", type=int, default=24)
    parser.add_argument("--images-per-species", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[15, 25])
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--primary-neg-dist", type=float, default=1.1)
    parser.add_argument("--secondary-neg-dist", type=float, default=1.4)
    parser.add_argument("--n-way", type=int, default=5)
    parser.add_argument("--n-query", type=int, default=5)
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--device",
        default=None,
        help="default: cuda if available, otherwise cpu"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("PyTorch:", torch.__version__, "| device:", device)

    comparison = []

    for route in args.routes:
        best = train_route(route, args, device)
        comparison.append({
            "route": route,
            "best_epoch": best["epoch"],
            "1_shot_closed": best["validation"]["1"]["closed_accuracy"],
            "5_shot_closed": best["validation"]["5"]["closed_accuracy"],
            "1_shot_open": best["validation"]["1"]["open_accuracy"],
            "5_shot_open": best["validation"]["5"]["open_accuracy"],
            "mean_open": best["mean_open_accuracy"],
        })

    comparison_df = pd.DataFrame(comparison)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(output_dir / "route_comparison.csv", index=False)

    print(comparison_df.to_string(index=False))

    # Tie-break rule documented in policy: prefer "crop" if mean_open is equal.
    max_open = comparison_df["mean_open"].max()
    is_tied = np.isclose(comparison_df["mean_open"], max_open, rtol=0, atol=1e-12)
    tied = comparison_df.loc[is_tied, "route"].tolist()

    if "crop" in tied:
        selected = "crop"
    else:
        selected = tied[0]

    print("Selected route (highest validation mean open accuracy):", selected)


if __name__ == "__main__":
    main()

# endregion
