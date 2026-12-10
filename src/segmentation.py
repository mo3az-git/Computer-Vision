"""Four-class animal semantic segmentation inference module (Member 2).

Public interface:
    segment_animal(image_rgb, parent_class) -> (class_mask, foreground_rgb)

Class IDs (from splits/labels.json):
    0: Background
    1: Birds
    2: Cats
    3: Dogs
"""

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints" / "segmentation"
MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
LABELS_PATH = ROOT / "splits" / "labels.json"

DEFAULT_IMAGE_SIZE = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PARENT_ALIASES = {
    "bird": "Birds",
    "birds": "Birds",
    "cat": "Cats",
    "cats": "Cats",
    "dog": "Dogs",
    "dogs": "Dogs",
}


class ConvBlock(nn.Module):
    """Two 3x3 Conv-BN-ReLU layers for U-Net decoder stages."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Upsample feature map, concatenate optional skip connection, refine with ConvBlock."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """U-Net segmentation model with a ResNet34 encoder (pure PyTorch + torchvision)."""

    def __init__(self, num_classes: int = 4, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet34(weights=weights)

        # Encoder stages
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64, H/2
        self.pool0 = backbone.maxpool
        self.enc1 = backbone.layer1  # 64, H/4
        self.enc2 = backbone.layer2  # 128, H/8
        self.enc3 = backbone.layer3  # 256, H/16
        self.enc4 = backbone.layer4  # 512, H/32

        # Decoder stages
        self.dec4 = DecoderBlock(512, 256, 256)  # H/16
        self.dec3 = DecoderBlock(256, 128, 128)  # H/8
        self.dec2 = DecoderBlock(128, 64, 64)    # H/4
        self.dec1 = DecoderBlock(64, 64, 64)     # H/2
        self.dec0 = DecoderBlock(64, 0, 32)      # H

        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        s0 = self.enc0(x)
        s1 = self.enc1(self.pool0(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        d = self.dec0(d, None)

        logits = self.head(d)
        if logits.shape[2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return logits


# Lazy-loaded module state
_model: Optional[ResNet34UNet] = None
_device: torch.device = torch.device("cpu")
_image_size: int = DEFAULT_IMAGE_SIZE
_seg_labels: Optional[dict] = None
_eval_transform: Optional[transforms.Compose] = None


def _load_segmentation_labels() -> dict:
    global _seg_labels
    if _seg_labels is None:
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)
        _seg_labels = labels["segmentation"]
    return _seg_labels


def load_model(
    model_path: Optional[Path] = None,
    device: Optional[str] = None,
) -> ResNet34UNet:
    """Lazy-load the trained ResNet34-UNet checkpoint in evaluation mode."""
    global _model, _device, _image_size, _eval_transform, _seg_labels

    if _model is not None and model_path is None and device is None:
        return _model

    selected_path = Path(model_path) if model_path is not None else MODEL_PATH
    if not selected_path.exists():
        raise FileNotFoundError(
            f"Segmentation checkpoint not found at: {selected_path}"
        )

    if device is not None:
        _device = torch.device(device)
    else:
        _device = torch.device("cpu")

    checkpoint = torch.load(selected_path, map_location="cpu", weights_only=True)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        cfg = checkpoint.get("config", {})
        _image_size = int(cfg.get("image_size", DEFAULT_IMAGE_SIZE))
        num_classes = int(cfg.get("num_classes", 4))
        if "segmentation_labels" in checkpoint:
            _seg_labels = checkpoint["segmentation_labels"]
    else:
        state_dict = checkpoint
        _image_size = DEFAULT_IMAGE_SIZE
        num_classes = 4

    _load_segmentation_labels()

    model = ResNet34UNet(num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(_device)
    model.eval()

    _eval_transform = transforms.Compose([
        transforms.Resize((_image_size, _image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    _model = model
    return _model


def _resolve_parent_id(parent_class: str) -> int:
    if not isinstance(parent_class, str):
        raise TypeError("parent_class must be a string ('Bird', 'Cat', or 'Dog').")
    key = PARENT_ALIASES.get(parent_class.strip().lower())
    if key is None:
        raise ValueError(
            f"Unsupported parent_class: {parent_class!r}. Expected Bird, Cat, or Dog."
        )
    seg_labels = _load_segmentation_labels()
    return int(seg_labels[key])


def segment_animal(
    image_rgb: np.ndarray,
    parent_class: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict four-class segmentation mask and extract original-color foreground.

    Args:
        image_rgb: RGB uint8 NumPy array of shape (H, W, 3), values 0-255.
        parent_class: Parent class name ('Bird', 'Cat', 'Dog', or plural equivalents).

    Returns:
        (class_mask, foreground_rgb):
            class_mask: uint8 NumPy array of shape (H, W) with class IDs 0..3 at original size.
            foreground_rgb: uint8 NumPy array of shape (H, W, 3) keeping original RGB pixels
                where class_mask == target parent ID, and 0 (black) everywhere else.
    """
    if not isinstance(image_rgb, np.ndarray):
        raise TypeError("image_rgb must be a NumPy array.")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape (height, width, 3).")
    if image_rgb.dtype != np.uint8:
        raise TypeError("image_rgb must use uint8 pixel values.")

    target_id = _resolve_parent_id(parent_class)
    model = load_model()

    orig_h, orig_w = image_rgb.shape[:2]
    pil_img = Image.fromarray(image_rgb, mode="RGB")
    input_tensor = _eval_transform(pil_img).unsqueeze(0).to(_device)

    with torch.no_grad():
        logits = model(input_tensor)
        pred_small = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # Nearest-neighbor resize back to original resolution to preserve exact class IDs
    mask_pil = Image.fromarray(pred_small, mode="L").resize(
        (orig_w, orig_h), resample=Image.NEAREST
    )
    class_mask = np.asarray(mask_pil, dtype=np.uint8)

    # Keep original RGB pixels only where predicted class matches the supplied parent class
    foreground_rgb = np.where(
        class_mask[:, :, None] == target_id,
        image_rgb,
        0,
    ).astype(np.uint8)

    return class_mask, foreground_rgb


if __name__ == "__main__":
    import csv
    import random
    import time

    with open(ROOT / "splits" / "images.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    t0 = time.perf_counter()
    load_model()
    load_s = time.perf_counter() - t0
    print(f"Loaded segmentation model on {_device} in {load_s:.4f}s (input size: {_image_size}x{_image_size})")

    rng = random.Random(42)
    singular_map = {"Birds": "Bird", "Cats": "Cat", "Dogs": "Dog"}
    total_time = 0.0
    total_count = 0

    for parent_plural, parent_singular in singular_map.items():
        val_rows = [
            r for r in rows
            if r["split"] == "val" and r["parent_class"] == parent_plural and r["empty_mask"] == "0"
        ]
        sample_rows = rng.sample(val_rows, min(10, len(val_rows)))
        empty_preds = 0
        cls_time = 0.0

        for r in sample_rows:
            img_path = ROOT / "CVDatasetFall26" / r["image_path"]
            with Image.open(img_path) as img:
                img_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

            start = time.perf_counter()
            mask, fg = segment_animal(img_rgb, parent_singular)
            cls_time += time.perf_counter() - start

            assert mask.shape == img_rgb.shape[:2], f"Mask shape mismatch: {mask.shape}"
            assert mask.dtype == np.uint8, f"Mask dtype mismatch: {mask.dtype}"
            assert fg.shape == img_rgb.shape, f"Foreground shape mismatch: {fg.shape}"
            assert fg.dtype == np.uint8, f"Foreground dtype mismatch: {fg.dtype}"
            if fg.sum() == 0:
                empty_preds += 1

        total_time += cls_time
        total_count += len(sample_rows)
        print(
            f"[{parent_singular}] checked {len(sample_rows)} val images | "
            f"empty foregrounds: {empty_preds} | avg latency: {cls_time / len(sample_rows) * 1000:.2f} ms"
        )

    print(
        f"\nOverall CPU latency ({total_count} images): "
        f"{total_time / total_count * 1000:.2f} ms/image"
    )
