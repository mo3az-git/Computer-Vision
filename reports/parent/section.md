# Data Preparation and Parent Classification

## 1. Dataset Preparation

The dataset contains 17,264 images distributed across three parent classes: Birds, Cats, and Dogs, with a total of 225 fine-grained subclasses.

| Parent Class | Images | Subclasses |
|---|---:|---:|
| Birds | 11,431 | 195 |
| Cats | 1,714 | 9 |
| Dogs | 4,119 | 21 |
| Total | 17,264 | 225 |

### Dataset Splitting

A species-level split was applied to bird species to support few-shot recognition experiments:

- Base species: 155
- Validation species: 20
- Test species: 20

An approximately 80/10/10 image-level split was applied to base bird species and all cat and dog breeds. Reserved bird species were excluded from training across the project models.

| Class | Training | Validation | Testing |
|---|---:|---:|---:|
| Birds | 7,269 | 2,095 | 2,067 |
| Cats | 1,369 | 169 | 176 |
| Dogs | 3,300 | 417 | 402 |
| Total | 11,938 | 2,681 | 2,645 |
| Percentage | 69.15% | 15.53% | 15.32% |

A fixed random seed of 42 was used for reproducibility. Validation checks confirmed that no image paths overlapped between the dataset splits.

## 2. Image Preprocessing

All images were converted to RGB and resized to 224 × 224 pixels. Images were converted into tensors and normalized using ImageNet mean and standard deviation values.

Training augmentation included:

- Random horizontal flipping.
- Random rotation within ±10 degrees.
- Random brightness, contrast, and saturation adjustments.

No random augmentation was applied during validation or testing.

## 3. Model Architecture

ResNet18 pretrained on ImageNet-1K was selected as the parent classification model.

The original fully connected layer was replaced with a new linear layer mapping 512 extracted features to three output classes.

Full fine-tuning was performed to adapt the pretrained model to the project dataset.

ResNet18 was selected to provide a balance between classification accuracy, computational efficiency, and integration requirements.

## 4. Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Architecture | ResNet18 |
| Training strategy | Full fine-tuning |
| Input size | 224 × 224 × 3 |
| Batch size | 32 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Weighted Cross Entropy |
| Random seed | 42 |
| Training device | AMD Radeon RX 6600 |
| GPU backend | DirectML |

Weighted Cross Entropy was used to address class imbalance. Class weights were calculated exclusively from the training set.

| Class | Weight |
|---|---:|
| Birds | 0.5474 |
| Cats | 2.9067 |
| Dogs | 1.2059 |

## 5. Training and Validation Results

| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.0897 | 97.70% | 0.0233 | 99.55% |
| 2 | 0.0322 | 99.20% | 0.0268 | 99.70% |
| 3 | 0.0252 | 99.27% | 0.0456 | 98.77% |
| 4 | 0.0294 | 99.16% | 0.0236 | 99.74% |
| 5 | 0.0297 | 99.23% | 0.0219 | 99.55% |
| 6 | 0.0089 | 99.77% | 0.0398 | 99.59% |
| 7 | 0.0128 | 99.74% | 0.0272 | 99.70% |
| 8 | 0.0169 | 99.54% | 0.0135 | 99.74% |
| 9 | 0.0150 | 99.68% | 0.0350 | 99.22% |
| 10 | 0.0158 | 99.57% | 0.0377 | 99.44% |

The checkpoint from epoch 4 was retained because it was the first model to achieve the highest validation accuracy of 99.74%.

Training curves: `training.png`

## 6. Final Testing Results

The selected checkpoint was evaluated on an independent test set containing 2,645 images.

- Test accuracy: 99.81%
- Correct predictions: 2,640
- Incorrect predictions: 5
- Macro F1-score: 99.50%

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Birds | 0.9981 | 1.0000 | 0.9990 | 2,067 |
| Cats | 1.0000 | 0.9773 | 0.9885 | 176 |
| Dogs | 0.9975 | 0.9975 | 0.9975 | 402 |
| Macro Average | 0.9985 | 0.9916 | 0.9950 | 2,645 |
| Weighted Average | 0.9981 | 0.9981 | 0.9981 | 2,645 |

Confusion matrix: `confusion_matrix.png`

Validation prediction examples: `validation_examples.png`

## 7. Computational Performance

| Metric | Result |
|---|---:|
| Total training time | 1,052.19 seconds |
| Total validation time | 84.70 seconds |
| Average training time per epoch | 105.22 seconds |
| Final testing time | 11.30 seconds |
| Observed GPU memory usage | 4.3 GB |

DirectML reported a CPU fallback for an operation within the Adam optimizer. Training and evaluation nevertheless completed successfully.

## 8. Inference and System Integration

The parent classification module provides the following interface:

`predict_parent(image_rgb)`

The function accepts an RGB NumPy image and returns one of the following labels: Bird, Cat, or Dog.

Lazy loading was implemented to avoid repeatedly loading the model weights. CPU inference was selected to improve portability and reserve GPU resources for other project models.

The inference interface was tested using 300 validation images, with 100 images selected from each parent class.

| Metric | Result |
|---|---:|
| Inference accuracy | 99.33% |
| Model loading time | 0.1046 seconds |
| Average inference latency | 20.94 ms |
| Total inference time | 6.2832 seconds |
| Inference throughput | 47.75 images/second |

Inference latency includes preprocessing, model execution, and prediction extraction, but excludes image loading from disk and initial model loading.

## 9. Limitations

The absence of overlapping image paths does not guarantee the absence of duplicate image content. Additionally, reserved bird species were excluded from project-specific training, but their absence from ImageNet pretraining cannot be guaranteed.

## 10. Conclusion

The fine-tuned ResNet18 achieved 99.81% test accuracy while maintaining low single-image inference latency on the CPU. These results support its use as the parent classification stage of the integrated animal recognition system.

The shared dataset splits also establish a consistent evaluation protocol for subsequent detection, segmentation, and few-shot recognition experiments.

## Evidence regeneration

Run `python training/generate_parent_report.py` from the repository root to regenerate the three figures without training or repeating full test evaluation. The original recorded timings and metrics are retained. The confusion matrix for the original run is uniquely reconstructed from the stored, full-precision per-class precision, recall and supports. Future training runs also save the directly computed matrix. The balanced nine-image validation visualization uses seed 42 and actual CPU predictions; `validation_predictions.csv` records the original image IDs and outputs. All nine selected images were correctly predicted in the separate evidence-generation run; this is not a replacement for the independent 2,645-image test result. Training screenshots must be authentic captures of the original training session.

When `RUN_TRAINING = False`, `training/train_parent.py` saves fresh evaluation measurements in `reevaluation_metrics.json` rather than overwriting the historical test results.
