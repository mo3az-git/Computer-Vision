"""Train and evaluate the four-class animal segmentation model (Member 2).

Architecture: U-Net with ImageNet-pretrained ResNet34 encoder (pure PyTorch + torchvision).
Classes (from splits/labels.json):
    0: Background
    1: Birds
    2: Cats
    3: Dogs

Usage (local or Google Colab):
    python training/train_segmentation.py --epochs 20 --batch-size 32
"""

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.segmentation import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    ResNet34UNet,
    load_model as load_inference_model,
    segment_animal,
)


CLASS_NAMES = ["Background", "Birds", "Cats", "Dogs"]
SINGULAR_MAP = {"Birds": "Bird", "Cats": "Cat", "Dogs": "Dog"}
# Color palette only for visualization figures (never used for recognition foregrounds)
MASK_PALETTE = np.array(
    [
        [20, 20, 20],     # 0: Background (dark gray)
        [52, 152, 219],   # 1: Birds (blue)
        [46, 204, 113],   # 2: Cats (green)
        [231, 76, 60],    # 3: Dogs (red)
    ],
    dtype=np.uint8,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml  # type: ignore

        if torch_directml.is_available():
            return torch_directml.device()
    except ImportError:
        pass
    return torch.device("cpu")


class AnimalSegmentationDataset(Dataset):
    """Dataset returning (image_tensor, four_class_mask_tensor) with paired augmentations."""

    def __init__(
        self,
        rows: List[dict],
        dataset_path: Path,
        seg_labels: Dict[str, int],
        image_size: int = 256,
        augment: bool = False,
    ):
        self.rows = rows
        self.dataset_path = dataset_path
        self.seg_labels = seg_labels
        self.image_size = image_size
        self.augment = augment
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        img_path = self.dataset_path / row["image_path"]
        mask_path = self.dataset_path / row["mask_path"]
        class_id = int(self.seg_labels[row["parent_class"]])

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        with Image.open(mask_path) as msk:
            mask_l = msk.convert("L")

        # Resize image (bilinear) and mask (nearest-neighbor to preserve class IDs)
        image = TF.resize(image, [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR)
        mask_l = TF.resize(mask_l, [self.image_size, self.image_size], interpolation=InterpolationMode.NEAREST)

        if self.augment:
            # Paired horizontal flip
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask_l = TF.hflip(mask_l)

            # Paired affine transform (rotation, small translation & scale)
            angle = random.uniform(-15.0, 15.0)
            max_dx = int(0.05 * self.image_size)
            max_dy = int(0.05 * self.image_size)
            translations = (random.randint(-max_dx, max_dx), random.randint(-max_dy, max_dy))
            scale = random.uniform(0.85, 1.15)
            image = TF.affine(
                image,
                angle=angle,
                translate=translations,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            mask_l = TF.affine(
                mask_l,
                angle=angle,
                translate=translations,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )

            # Color augmentation on RGB image only
            image = self.color_jitter(image)

        img_tensor = TF.to_tensor(image)
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        mask_np = np.asarray(mask_l, dtype=np.uint8)
        target_np = np.where(mask_np > 127, class_id, 0).astype(np.int64)
        target_tensor = torch.from_numpy(target_np)

        return img_tensor, target_tensor


class CombinedCEDiceLoss(nn.Module):
    """Equal-weighted Cross-Entropy + Multi-Class Soft Dice loss."""

    def __init__(self, num_classes: int = 4, ce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)

        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_oh, dim=dims)
        cardinality = torch.sum(probs + targets_oh, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_per_class.mean()

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def update_confusion_matrix(
    conf_mat: torch.Tensor, preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 4
) -> None:
    """Accumulate pixel-level confusion matrix (rows=target, cols=pred)."""
    with torch.no_grad():
        k = (targets >= 0) & (targets < num_classes)
        indices = num_classes * targets[k].to(torch.int64) + preds[k].to(torch.int64)
        conf_mat += torch.bincount(indices, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        ).cpu()


def metrics_from_confusion_matrix(conf_mat: torch.Tensor) -> Dict[str, float]:
    """Compute per-class IoU/Dice, 4-class mIoU/mDice, foreground-only mIoU/mDice, and pixel accuracy."""
    cm = conf_mat.to(torch.float64)
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp

    iou_denom = tp + fp + fn
    dice_denom = 2.0 * tp + fp + fn

    per_class_iou = torch.where(iou_denom > 0, tp / iou_denom, torch.zeros_like(tp))
    per_class_dice = torch.where(dice_denom > 0, (2.0 * tp) / dice_denom, torch.zeros_like(tp))

    pixel_acc = (tp.sum() / cm.sum()).item() if cm.sum() > 0 else 0.0

    result = {
        "pixel_acc": float(pixel_acc),
        "miou": float(per_class_iou.mean().item()),
        "fg_miou": float(per_class_iou[1:].mean().item()),
        "mdice": float(per_class_dice.mean().item()),
        "fg_mdice": float(per_class_dice[1:].mean().item()),
    }
    for idx, name in enumerate(CLASS_NAMES):
        key = name.lower()
        result[f"iou_{key}"] = float(per_class_iou[idx].item())
        result[f"dice_{key}"] = float(per_class_dice[idx].item())
    return result


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
    scaler: torch.amp.GradScaler = None,
    use_amp: bool = False,
) -> Tuple[float, Dict[str, float]]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    conf_mat = torch.zeros((4, 4), dtype=torch.int64)

    with torch.set_grad_enabled(is_train):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_size = images.size(0)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            if use_amp and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda"):
                    logits = model(images)
                    loss = criterion(logits, targets)
                if is_train:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, targets)
                if is_train:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            update_confusion_matrix(conf_mat, preds.detach().cpu(), targets.detach().cpu(), num_classes=4)

    avg_loss = total_loss / max(1, total_samples)
    metrics = metrics_from_confusion_matrix(conf_mat)
    return avg_loss, metrics


def save_training_curves(history: List[dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title("Loss (CE + Dice)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_miou"] for h in history], label="Train mIoU (4-cls)", marker="o", markersize=3)
    axes[1].plot(epochs, [h["val_miou"] for h in history], label="Val mIoU (4-cls)", marker="o", markersize=3)
    axes[1].plot(epochs, [h["val_fg_miou"] for h in history], label="Val FG mIoU (3-cls)", linestyle="--")
    axes[1].set_title("Mean IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    for cls_name in CLASS_NAMES:
        key = f"val_iou_{cls_name.lower()}"
        axes[2].plot(epochs, [h[key] for h in history], label=cls_name, marker="o", markersize=3)
    axes[2].set_title("Validation Per-Class IoU")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("IoU")
    axes[2].set_ylim(0, 1.0)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    return MASK_PALETTE[np.clip(mask, 0, len(MASK_PALETTE) - 1)]


def save_validation_examples(
    val_rows: List[dict],
    dataset_path: Path,
    seg_labels: Dict[str, int],
    model_path: Path,
    out_path: Path,
    seed: int = 42,
    samples_per_parent: int = 2,
) -> None:
    """Save a grid of validation examples (Original | GT Mask | Pred Mask | Original-Color FG)."""
    load_inference_model(model_path=model_path, device="cpu")
    rng = random.Random(seed)

    chosen = []
    for parent in ["Birds", "Cats", "Dogs"]:
        candidates = [r for r in val_rows if r["parent_class"] == parent]
        chosen.extend(rng.sample(candidates, min(samples_per_parent, len(candidates))))

    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original RGB", "Ground Truth Mask", "Predicted Class Mask", "Predicted RGB Foreground"]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold")

    for r_idx, row in enumerate(chosen):
        img_path = dataset_path / row["image_path"]
        mask_path = dataset_path / row["mask_path"]
        parent_plural = row["parent_class"]
        parent_singular = SINGULAR_MAP[parent_plural]
        target_id = int(seg_labels[parent_plural])

        with Image.open(img_path) as img:
            img_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as msk:
            gt_bin = np.asarray(msk.convert("L"), dtype=np.uint8) > 127
        gt_mask = np.where(gt_bin, target_id, 0).astype(np.uint8)

        pred_mask, pred_fg = segment_animal(img_rgb, parent_singular)

        # Sample IoU for the target animal class
        inter = np.logical_and(gt_mask == target_id, pred_mask == target_id).sum()
        union = np.logical_or(gt_mask == target_id, pred_mask == target_id).sum()
        sample_iou = inter / union if union > 0 else 0.0

        axes[r_idx, 0].imshow(img_rgb)
        axes[r_idx, 0].set_ylabel(
            f"{parent_singular}\n{row['subclass']}\nIoU={sample_iou:.3f}",
            fontsize=9,
        )
        axes[r_idx, 1].imshow(colorize_mask(gt_mask))
        axes[r_idx, 2].imshow(colorize_mask(pred_mask))
        axes[r_idx, 3].imshow(pred_fg)

        for c in range(4):
            axes[r_idx, c].set_xticks([])
            axes[r_idx, c].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_full_test_inference(
    all_test_rows: List[dict],
    dataset_path: Path,
    model_path: Path,
    device: torch.device,
    latency_sample_size: int = 150,
    seed: int = 42,
) -> Dict[str, object]:
    """Check full-set inference failures (empty foregrounds) and measure CPU single-image latency."""
    # 1. Full test set empty-foreground check on active device
    load_inference_model(model_path=model_path, device=str(device))
    empty_fg_total = 0
    empty_fg_by_parent = {"Birds": 0, "Cats": 0, "Dogs": 0}
    total_by_parent = {"Birds": 0, "Cats": 0, "Dogs": 0}

    t_start = time.perf_counter()
    for row in all_test_rows:
        parent_plural = row["parent_class"]
        parent_singular = SINGULAR_MAP[parent_plural]
        total_by_parent[parent_plural] += 1
        with Image.open(dataset_path / row["image_path"]) as img:
            img_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        _, fg = segment_animal(img_rgb, parent_singular)
        if int(fg.sum()) == 0:
            empty_fg_total += 1
            empty_fg_by_parent[parent_plural] += 1
    full_infer_time_s = time.perf_counter() - t_start

    # 2. Measure portable CPU single-image latency (excluding disk I/O)
    load_inference_model(model_path=model_path, device="cpu")
    rng = random.Random(seed)
    per_cls = max(1, latency_sample_size // 3)
    sample_rows = []
    for parent in ["Birds", "Cats", "Dogs"]:
        pool = [r for r in all_test_rows if r["parent_class"] == parent]
        sample_rows.extend(rng.sample(pool, min(per_cls, len(pool))))

    loaded_imgs = []
    for row in sample_rows:
        with Image.open(dataset_path / row["image_path"]) as img:
            loaded_imgs.append((np.asarray(img.convert("RGB"), dtype=np.uint8), SINGULAR_MAP[row["parent_class"]]))

    # Warmup
    if loaded_imgs:
        segment_animal(loaded_imgs[0][0], loaded_imgs[0][1])

    cpu_t0 = time.perf_counter()
    for img_rgb, parent_singular in loaded_imgs:
        segment_animal(img_rgb, parent_singular)
    cpu_total_s = time.perf_counter() - cpu_t0
    cpu_avg_ms = (cpu_total_s / max(1, len(loaded_imgs))) * 1000.0

    return {
        "full_test_count": len(all_test_rows),
        "empty_foreground_count": empty_fg_total,
        "foreground_coverage": float((len(all_test_rows) - empty_fg_total) / max(1, len(all_test_rows))),
        "empty_foreground_by_parent": empty_fg_by_parent,
        "total_by_parent": total_by_parent,
        "full_test_inference_time_s": round(full_infer_time_s, 4),
        "cpu_latency_sample_count": len(loaded_imgs),
        "cpu_single_image_ms": round(cpu_avg_ms, 2),
    }


def parse_args() -> argparse.Namespace:
    default_workers = 0 if platform.system() == "Windows" else 2
    parser = argparse.ArgumentParser(description="Train 4-class animal segmentation (ResNet34-UNet).")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root containing CVDatasetFall26 and splits.")
    parser.add_argument("--dataset-path", type=Path, default=None, help="Optional override for CVDatasetFall26 directory (e.g. Kaggle /kaggle/input/...).")
    parser.add_argument("--splits-path", type=Path, default=None, help="Optional override for splits directory.")
    parser.add_argument("--output-root", type=Path, default=None, help="Optional writable directory for checkpoints/ and reports/ (e.g. /kaggle/working).")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training/evaluation batch size.")
    parser.add_argument("--image-size", type=int, default=256, help="Square input resolution.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate for AdamW.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW.")
    parser.add_argument("--num-workers", type=int, default=default_workers, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--no-pretrained", action="store_true", help="Train ResNet34 encoder from scratch.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    root = args.root.resolve()
    output_root = args.output_root.resolve() if args.output_root is not None else root
    dataset_path = args.dataset_path.resolve() if args.dataset_path is not None else (root / "CVDatasetFall26")
    splits_path = args.splits_path.resolve() if args.splits_path is not None else (root / "splits")
    checkpoint_dir = output_root / "checkpoints" / "segmentation"
    report_dir = output_root / "reports" / "segmentation"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    device = select_device()
    use_amp = (device.type == "cuda") and (not args.no_amp)
    print(f"Device: {device} | AMP: {use_amp} | PyTorch: {torch.__version__} | TorchVision: {torchvision.__version__}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    with open(splits_path / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    seg_labels = labels["segmentation"]

    with open(splits_path / "images.csv", "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    # Partition rows using shared splits; exclude empty_mask == 1 from supervised mask training/metrics
    splits_clean: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    excluded_empty: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    all_test_rows: List[dict] = []

    for row in all_rows:
        sp = row["split"]
        if sp == "test":
            all_test_rows.append(row)
        if row.get("empty_mask", "0") == "1":
            excluded_empty[sp] += 1
            continue
        splits_clean[sp].append(row)

    print("\nDataset split summary (excluding empty_mask=1 from supervised training/metrics):")
    for sp in ["train", "val", "test"]:
        print(f"  {sp:5s}: {len(splits_clean[sp]):5d} valid masks | {excluded_empty[sp]:2d} empty masks excluded")

    train_ds = AnimalSegmentationDataset(
        splits_clean["train"], dataset_path, seg_labels, image_size=args.image_size, augment=True
    )
    val_ds = AnimalSegmentationDataset(
        splits_clean["val"], dataset_path, seg_labels, image_size=args.image_size, augment=False
    )
    test_ds = AnimalSegmentationDataset(
        splits_clean["test"], dataset_path, seg_labels, image_size=args.image_size, augment=False
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory
    )

    model = ResNet34UNet(num_classes=4, pretrained=not args.no_pretrained).to(device)
    criterion = CombinedCEDiceLoss(num_classes=4, ce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    config = {
        "architecture": "ResNet34UNet",
        "pretrained_encoder": not args.no_pretrained,
        "num_classes": 4,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "loss": "0.5 * CrossEntropyLoss + 0.5 * MultiClassSoftDiceLoss",
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "seed": args.seed,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "selection_metric": "val_miou",
    }

    best_val_miou = -1.0
    best_epoch = -1
    best_model_path = checkpoint_dir / "best_model.pth"
    history: List[dict] = []

    print("\nStarting training...")
    total_train_time_s = 0.0
    total_val_time_s = 0.0

    for epoch in range(1, args.epochs + 1):
        t_train = time.perf_counter()
        train_loss, train_m = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler, use_amp=use_amp
        )
        train_elapsed = time.perf_counter() - t_train
        total_train_time_s += train_elapsed

        t_val = time.perf_counter()
        val_loss, val_m = run_epoch(model, val_loader, criterion, device, optimizer=None, use_amp=use_amp)
        val_elapsed = time.perf_counter() - t_val
        total_val_time_s += val_elapsed

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        record = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(train_loss, 5),
            "train_miou": round(train_m["miou"], 5),
            "train_fg_miou": round(train_m["fg_miou"], 5),
            "train_mdice": round(train_m["mdice"], 5),
            "train_pixel_acc": round(train_m["pixel_acc"], 5),
            "val_loss": round(val_loss, 5),
            "val_miou": round(val_m["miou"], 5),
            "val_fg_miou": round(val_m["fg_miou"], 5),
            "val_mdice": round(val_m["mdice"], 5),
            "val_fg_mdice": round(val_m["fg_mdice"], 5),
            "val_pixel_acc": round(val_m["pixel_acc"], 5),
            "val_iou_background": round(val_m["iou_background"], 5),
            "val_iou_birds": round(val_m["iou_birds"], 5),
            "val_iou_cats": round(val_m["iou_cats"], 5),
            "val_iou_dogs": round(val_m["iou_dogs"], 5),
            "train_time_s": round(train_elapsed, 2),
            "val_time_s": round(val_elapsed, 2),
        }
        history.append(record)

        marker = ""
        if val_m["miou"] > best_val_miou:
            best_val_miou = val_m["miou"]
            best_epoch = epoch
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": cpu_state,
                    "config": config,
                    "segmentation_labels": seg_labels,
                    "best_epoch": best_epoch,
                    "best_val_miou": best_val_miou,
                },
                best_model_path,
            )
            marker = " * BEST"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} mIoU: {train_m['miou']:.4f} | "
            f"Val Loss: {val_loss:.4f} mIoU: {val_m['miou']:.4f} (FG: {val_m['fg_miou']:.4f}) "
            f"[BG:{val_m['iou_background']:.3f} B:{val_m['iou_birds']:.3f} "
            f"C:{val_m['iou_cats']:.3f} D:{val_m['iou_dogs']:.3f}] | "
            f"{train_elapsed + val_elapsed:.1f}s{marker}"
        )

    # Save config.json alongside checkpoint
    with open(checkpoint_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": config,
                "segmentation_labels": seg_labels,
                "best_epoch": best_epoch,
                "best_val_miou": round(best_val_miou, 5),
            },
            f,
            indent=2,
        )

    # Save epoch-level metrics.csv
    metrics_csv_path = report_dir / "metrics.csv"
    with open(metrics_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Save training curves plot
    save_training_curves(history, report_dir / "training.png")

    # Reload best checkpoint and evaluate on independent test set
    print(f"\nEvaluating best checkpoint (epoch {best_epoch}, val mIoU={best_val_miou:.4f}) on test set...")
    ckpt = torch.load(best_model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    t_test = time.perf_counter()
    test_loss, test_m = run_epoch(model, test_loader, criterion, device, optimizer=None, use_amp=use_amp)
    test_time_s = time.perf_counter() - t_test

    print(
        f"Test Loss: {test_loss:.4f} | mIoU (4-cls): {test_m['miou']:.4f} | "
        f"FG mIoU (3-cls): {test_m['fg_miou']:.4f} | mDice: {test_m['mdice']:.4f} | "
        f"Pixel Acc: {test_m['pixel_acc']:.4f}"
    )
    print(
        f"Test Per-Class IoU  -> BG: {test_m['iou_background']:.4f}, "
        f"Birds: {test_m['iou_birds']:.4f}, Cats: {test_m['iou_cats']:.4f}, Dogs: {test_m['iou_dogs']:.4f}"
    )
    print(
        f"Test Per-Class Dice -> BG: {test_m['dice_background']:.4f}, "
        f"Birds: {test_m['dice_birds']:.4f}, Cats: {test_m['dice_cats']:.4f}, Dogs: {test_m['dice_dogs']:.4f}"
    )

    # Full-set inference coverage check + CPU latency benchmark
    print("\nRunning full-test inference coverage check and CPU latency benchmark...")
    infer_stats = evaluate_full_test_inference(
        all_test_rows=all_test_rows,
        dataset_path=dataset_path,
        model_path=best_model_path,
        device=device,
        latency_sample_size=150,
        seed=args.seed,
    )
    print(
        f"Full-test coverage: {infer_stats['foreground_coverage']*100:.2f}% "
        f"(empty foregrounds: {infer_stats['empty_foreground_count']}/{infer_stats['full_test_count']}) | "
        f"CPU latency: {infer_stats['cpu_single_image_ms']:.2f} ms/img"
    )

    # Save validation examples figure
    print("Generating validation_examples.png...")
    save_validation_examples(
        val_rows=splits_clean["val"],
        dataset_path=dataset_path,
        seg_labels=seg_labels,
        model_path=best_model_path,
        out_path=report_dir / "validation_examples.png",
        seed=args.seed,
        samples_per_parent=2,
    )

    # Save timing.csv
    timing_rows = [
        {"stage": "training_total", "seconds": round(total_train_time_s, 2), "device": str(device), "batch_size": args.batch_size},
        {"stage": "validation_total", "seconds": round(total_val_time_s, 2), "device": str(device), "batch_size": args.batch_size},
        {"stage": "test_batched_eval", "seconds": round(test_time_s, 2), "device": str(device), "batch_size": args.batch_size},
        {"stage": "test_full_inference", "seconds": infer_stats["full_test_inference_time_s"], "device": str(device), "batch_size": 1},
        {"stage": "cpu_single_image_ms", "seconds": round(infer_stats["cpu_single_image_ms"] / 1000.0, 5), "device": "cpu", "batch_size": 1},
    ]
    with open(report_dir / "timing.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "seconds", "device", "batch_size"])
        writer.writeheader()
        writer.writerows(timing_rows)

    # Save test_metrics.json
    test_summary = {
        "best_epoch": best_epoch,
        "best_val_miou": round(best_val_miou, 5),
        "test_loss": round(test_loss, 5),
        "test_metrics_clean_masks": {k: round(v, 5) for k, v in test_m.items()},
        "split_counts_used": {sp: len(splits_clean[sp]) for sp in ["train", "val", "test"]},
        "excluded_empty_masks": excluded_empty,
        "full_test_inference": infer_stats,
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "os": platform.platform(),
        },
    }
    with open(report_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)

    print(f"\nDone! Checkpoint saved to: {best_model_path}")
    print(f"Report artifacts saved to: {report_dir}")


if __name__ == "__main__":
    main()
