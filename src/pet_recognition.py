"""Cat and dog breed recognition on original and segmented images (Part E)."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]
ROUTE_PATHS = {
    "original": ROOT / "checkpoints" / "pet_original" / "finetuned" / "best_model.pth",
    "segmented": ROOT / "checkpoints" / "pet_masked" / "finetuned" / "best_model.pth",
}
MODEL_PATH = ROUTE_PATHS["segmented"]
PRETRAINED = models.EfficientNet_B0_Weights.IMAGENET1K_V1
IMAGE_SIZE = (224, 224)
MEAN = list(PRETRAINED.transforms().mean)
STD = list(PRETRAINED.transforms().std)


def image_transform(training=False):
    # Resize the whole photo (no center crop) so ears, tails and legs stay in the picture.
    steps = [transforms.Resize(IMAGE_SIZE, interpolation=transforms.InterpolationMode.BILINEAR)]
    if training:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.PILToTensor(), transforms.ConvertImageDtype(torch.float32),
              transforms.Normalize(mean=MEAN, std=STD)]
    return transforms.Compose(steps)


def build_model(num_classes, pretrained=False):
    """EfficientNet-B0 with a frozen backbone and a new breed layer."""
    model = models.efficientnet_b0(weights=PRETRAINED if pretrained else None)
    model.requires_grad_(False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    # Eval mode keeps BatchNorm and dropout fixed; only the new layer learns.
    return model.eval()


def decode(scores, is_dog, cat_count):
    """Pick the best breed among the cat breeds or the dog breeds, never both."""
    cat_ids = scores[:, :cat_count].argmax(dim=1)
    dog_ids = scores[:, cat_count:].argmax(dim=1) + cat_count
    return torch.where(is_dog, dog_ids, cat_ids)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    breeds = checkpoint["breeds"]
    model = build_model(len(breeds["Cat"]) + len(breeds["Dog"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, breeds


@lru_cache(maxsize=2)
def load_route_model(route="segmented"):
    """Load and cache the pet breed model for 'original' or 'segmented'."""
    if route not in ROUTE_PATHS:
        raise ValueError('route must be "original" or "segmented"')
    path = ROUTE_PATHS[route]
    if not path.is_file():
        raise FileNotFoundError(f"Pet checkpoint missing for {route} route: {path}")
    return load_checkpoint(path)


def _exam_model():
    return load_route_model("segmented")


@torch.inference_mode()
def predict_breed(foreground_rgb, parent_class, route="segmented"):
    """Return the breed name for an H x W x 3 uint8 RGB image of a 'Cat' or 'Dog'."""
    if parent_class not in ("Cat", "Dog"):
        raise ValueError('parent_class must be "Cat" or "Dog"')
    model, breeds = load_route_model(route)
    image = image_transform()(Image.fromarray(np.asarray(foreground_rgb, dtype=np.uint8)))
    scores = model(image.unsqueeze(0))
    cat_count = len(breeds["Cat"])
    label = decode(scores, torch.tensor([parent_class == "Dog"]), cat_count).item()
    return breeds[parent_class][label - cat_count if parent_class == "Dog" else label]


def predict_pet_breeds(original_rgb, foreground_rgb, parent_class):
    """Run both original-image and segmented-image pet breed models (Part E)."""
    if parent_class not in ("Cat", "Dog"):
        raise ValueError('parent_class must be "Cat" or "Dog"')
    original_prediction = predict_breed(original_rgb, parent_class, route="original")
    fg_arr = None if foreground_rgb is None else np.asarray(foreground_rgb)
    foreground_empty = fg_arr is None or fg_arr.size == 0 or not bool(fg_arr.any())
    segmented_view = original_rgb if foreground_empty else fg_arr
    segmented_prediction = predict_breed(segmented_view, parent_class, route="segmented")
    return {
        "original_prediction": original_prediction,
        "segmented_prediction": segmented_prediction,
        "foreground_empty": foreground_empty,
        "segmented_fallback_used": foreground_empty,
    }
