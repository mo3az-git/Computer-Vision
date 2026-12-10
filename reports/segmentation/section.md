# Four-Class Animal Semantic Segmentation

## 1. Task Overview and Dataset Preparation

This stage trains a single multi-class semantic segmentation model to label every pixel into one of four classes defined in `splits/labels.json`:

| Class ID | Class Name | Source Mapping |
|---:|---|---|
| 0 | Background | Pixels with binary mask value $\le 127$ |
| 1 | Birds | Foreground pixels ($> 127$) for rows with `parent_class = Birds` |
| 2 | Cats | Foreground pixels ($> 127$) for rows with `parent_class = Cats` |
| 3 | Dogs | Foreground pixels ($> 127$) for rows with `parent_class = Dogs` |

### Shared Splits and Handling of Data Quality Edge Cases

All experiments strictly use the shared image partitions from `splits/images.csv` (seed 42) without modifying or re-splitting the dataset:

- **Grayscale images (8 bird images):** 6 in training and 2 in testing have `image_mode = L`. All images are converted to 3-channel RGB (`Image.convert("RGB")`) at load time.
- **Empty ground-truth masks (13 pet images):** The manifest flags 13 images with `empty_mask = 1` (10 in training: 6 dogs, 4 cats; 2 in validation: 2 dogs; 1 in testing: 1 cat). These annotations contain only background despite depicting animals, so they were excluded from supervised loss computation and clean-mask IoU/Dice evaluation to avoid teaching the model to suppress valid pet foregrounds. The shared split files remain unchanged, and full-set inference coverage was evaluated on all 2,645 test images (including the 1 empty-mask test image).

| Split | Total Rows | Excluded (`empty_mask = 1`) | Used for Supervised Masks |
|---|---:|---:|---:|
| Train | 11,938 | 10 (6 Dogs, 4 Cats) | 11,928 |
| Validation | 2,681 | 2 (2 Dogs) | 2,679 |
| Test | 2,645 | 1 (1 Cat) | 2,644 |
| **Total** | **17,264** | **13** | **17,251** |

---

## 2. Preprocessing and Data Augmentation

- **Input resolution:** Images are resized to 256 × 256 using bilinear interpolation and normalized with ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Mask resizing:** Class masks are always resized using **nearest-neighbor interpolation** (`InterpolationMode.NEAREST` / `Image.NEAREST`) so discrete class IDs (0–3) are never corrupted.
- **Training-only paired augmentations:**
  - Random horizontal flip ($p = 0.5$) applied identically to image and mask.
  - Random affine transformation (rotation $\pm 15^\circ$, translation $\pm 5\%$, scale $0.85\text{–}1.15$) with bilinear interpolation for the image and nearest-neighbor (`fill = 0`) for the mask.
  - Color jitter (`brightness = 0.2`, `contrast = 0.2`, `saturation = 0.2`) applied to the RGB image only.
- **Validation and testing:** Deterministic resize and normalization only.

---

## 3. Model Architecture and Training Configuration

We implemented a **U-Net with an ImageNet-pretrained ResNet34 encoder (`ResNet34UNet`)** in pure PyTorch and `torchvision` (requiring no external segmentation library dependencies for downstream teammates):

- **Encoder:** ResNet34 stages (`conv1/bn1/relu` through `layer4`, downsampling to $H/32$ with 512 channels), initialized with `ResNet34_Weights.IMAGENET1K_V1` and trained with full fine-tuning.
- **Decoder:** Five upsampling stages with bilinear upsampling, skip-connection concatenation from encoder stages, and double `Conv2d(3×3) -> BatchNorm2d -> ReLU` refinement blocks, followed by a `1×1` convolution head outputting 4 class logits.

| Parameter | Configuration |
|---|---|
| Framework | PyTorch 2.11.0+cu130, TorchVision 0.26.0+cu130 |
| Architecture | ResNet34-UNet (`ResNet34UNet`) |
| Training strategy | Full fine-tuning (ImageNet-1K pretrained encoder) |
| Input size | 256 × 256 × 3 |
| Output classes | 4 (`Background`, `Birds`, `Cats`, `Dogs`) |
| Batch size | 32 |
| Epochs | 20 |
| Optimizer | AdamW (`lr = 3e-4`, `weight_decay = 1e-4`) |
| LR Scheduler | CosineAnnealingLR (`eta_min = 1e-6`) |
| Loss function | `0.5 * CrossEntropyLoss + 0.5 * MultiClassSoftDiceLoss` |
| Mixed precision | CUDA AMP (`torch.amp.autocast`) |
| Selection metric | Validation 4-class mIoU |
| Random seed | 42 |
| Training hardware | Kaggle NVIDIA Tesla T4 (CUDA) |

---

## 4. Training and Validation Results

Metrics were computed globally from an accumulated 4 × 4 pixel-level confusion matrix across each entire split (preventing per-image absent-class bias). Both 4-class mIoU (including background) and 3-class foreground-only mIoU are reported.

| Epoch | Train Loss | Train mIoU | Val Loss | Val mIoU (4-cls) | Val FG mIoU (3-cls) | Val mDice | Val Pixel Acc |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4235 | 72.48% | 0.3855 | 78.73% | 73.24% | 87.79% | 95.00% |
| 5 | 0.1136 | 86.18% | 0.3195 | 83.68% | 79.42% | 90.89% | 96.52% |
| 10 | 0.0747 | 90.56% | 0.3034 | 87.81% | 84.77% | 93.41% | 97.21% |
| 15 | 0.0571 | 92.70% | 0.2855 | 91.79% | 89.84% | 95.69% | 97.98% |
| 18 | 0.0507 | 93.46% | 0.2824 | 92.68% | 90.99% | 96.18% | 98.12% |
| **19** | **0.0510** | **93.50%** | **0.2821** | **92.76%** | **91.08%** | **96.22%** | **98.14%** |
| 20 | 0.0500 | 93.56% | 0.2818 | 92.75% | 91.08% | 96.22% | 98.14% |

The checkpoint from **Epoch 19** was selected as the best model (`val_miou = 0.92755`, saved as a CPU-compatible checkpoint in `checkpoints/segmentation/best_model.pth`). Full epoch-by-epoch logs are recorded in `metrics.csv`.

- Training curves: `training.png`
- Training log screenshot: `training_screenshot.png`
- Validation visual examples (Birds, Cats, Dogs): `validation_examples.png`

---

## 5. Independent Test Set Evaluation

The frozen Epoch 19 checkpoint was evaluated once on the independent test split (2,644 images with valid ground-truth masks).

### Overall Test Metrics

| Metric | Value |
|---|---:|
| Test Loss (CE + Dice) | 0.2809 |
| Pixel Accuracy | **98.17%** |
| Mean IoU (4 classes, incl. Background) | **92.94%** |
| Foreground Mean IoU (Birds, Cats, Dogs) | **91.33%** |
| Mean Dice (4 classes, incl. Background) | **96.32%** |
| Foreground Mean Dice (Birds, Cats, Dogs) | **95.46%** |

### Per-Class Test Breakdown

| Class | IoU | Dice |
|---|---:|---:|
| Background (0) | 97.76% | 98.87% |
| Birds (1) | 90.13% | 94.81% |
| Cats (2) | 92.19% | 95.94% |
| Dogs (3) | 91.66% | 95.65% |

### Full-Set Inference Coverage (All 2,645 Test Images)

To verify downstream reliability for Members 4, 5, and 6, `segment_animal(image_rgb, parent_class)` was run on all **2,645** test images (2,067 Birds, 176 Cats, 402 Dogs), including the 1 cat image with an empty ground-truth mask:

- **Empty foreground predictions:** `0 / 2,645` (0 Birds, 0 Cats, 0 Dogs)
- **Foreground coverage:** **100.00%**

---

## 6. Inference Interface and Measured Timing

`src/segmentation.py` exposes `segment_animal(image_rgb, parent_class)` with lazy CPU-compatible checkpoint loading:

- **Input:** `image_rgb` (`uint8` NumPy array of shape `H × W × 3`, values `0–255`) and `parent_class` (`"Bird"`, `"Cat"`, or `"Dog"`).
- **Output:** `(class_mask, foreground_rgb)` where `class_mask` is an original-resolution `H × W` `uint8` array of class IDs `0–3` (nearest-neighbor upsampled) and `foreground_rgb` is an original-resolution `H × W × 3` `uint8` RGB image retaining the **original image pixels** where `class_mask == target_parent_id` and pure black `(0, 0, 0)` elsewhere.

| Stage | Measured Time | Device | Batch Size |
|---|---:|---|---:|
| Total Training (20 epochs) | 3,190.88 s (53.18 min) | CUDA (Tesla T4) | 32 |
| Total Validation (20 epochs) | 431.40 s (7.19 min) | CUDA (Tesla T4) | 32 |
| Batched Test Evaluation (2,644 imgs) | 86.83 s | CUDA (Tesla T4) | 32 |
| Full Test Inference (`segment_animal`, 2,645 imgs) | 58.06 s (21.95 ms/img) | CUDA (Tesla T4) | 1 |
| Single-Image CPU Latency (150-img balanced sample, excl. I/O) | 163.42 ms/img | CPU | 1 |

Full timing records are saved in `timing.csv`, and complete structured test outputs are stored in `test_metrics.json`.

---

## 7. Limitations and Notes for Downstream Integration

1. **Resolution trade-off:** Predictions are computed at 256 × 256 and nearest-neighbor upsampled to original dimensions. Very thin structures (e.g., fine bird legs or whiskers) can show slight stair-stepping at high original resolutions, though overall foreground IoU exceeds 90% on all three animal classes.
2. **Dependency on Stage 1 parent class:** `segment_animal` extracts the foreground for the supplied `parent_class`. If Stage 1 misclassifies a pet or bird, the returned foreground may be empty; downstream consumers (Members 4–6) should still check for empty foregrounds (`foreground_rgb.sum() == 0`) as documented in the shared protocol.
3. **Checkpoint portability:** `checkpoints/segmentation/best_model.pth` (~98 MB) stores CPU tensors and loads on CPU by default with zero external library dependencies beyond `torch` and `torchvision`.
