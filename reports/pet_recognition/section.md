# Part E: Cat and dog breed recognition

## Data and method

We trained one model on original photos and another on segmented photos. For the segmented photos we used the masks predicted by the Part B model, kept the animal's original RGB pixels and set the background to black. Both runs used the same [shared split](../../splits/images.csv).

| Split | Cats | Dogs | Total | Share |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,369 | 3,300 | 4,669 | 80.04% |
| Validation | 169 | 417 | 586 | 10.05% |
| Test | 176 | 402 | 578 | 9.91% |

Both models are EfficientNet-B0, starting from the same ImageNet weights. Images are resized to 224 × 224 with ImageNet normalization, and flipped at random during training. We froze the pretrained backbone and trained a new 30-breed layer (9 cat breeds, then 21 dog breeds from [labels.json](../../splits/labels.json)) for 8 epochs with cross-entropy and AdamW (batch size 16, learning rate 0.001, weight decay 0.01, seed 42).

We kept the epoch with the best average of cat and dog macro F1 on validation: epoch 3 for the original model and epoch 6 for the segmented model. The test split was used once, after both models were chosen. The known cat or dog class limits the breed choices. Empty masks were left out of the training loss and counted as wrong answers in every score.

## Results

| Split | Animal | Images | Original accuracy | Original macro F1 | Segmented accuracy | Segmented macro F1 | Empty masks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Cat | 1,369 | 96.49% | 96.53% | 97.52% | 97.65% | 3 |
| Training | Dog | 3,300 | 97.70% | 97.67% | 99.06% | 99.10% | 3 |
| Validation | Cat | 169 | 92.31% | 92.40% | 89.94% | 90.36% | 1 |
| Validation | Dog | 417 | 94.48% | 94.43% | 92.33% | 92.36% | 1 |
| Test | Cat | 176 | 89.77% | 89.69% | 92.05% | 92.10% | 0 |
| Test | Dog | 402 | 96.52% | 96.56% | 94.03% | 94.06% | 0 |

Training scores are from the training pass of the chosen epoch. The original photos scored higher on validation for both animals. On test, the segmented model did better on cats and worse on dogs. In the first dog example below, the original model called an American Bulldog an American Pit Bull Terrier, while the segmented model got it right.

## Timing (seconds)

Both models ran on an NVIDIA GeForce RTX 5060 Laptop GPU with batch size 16.

| Stage | Original | Segmented |
| --- | ---: | ---: |
| Full fit | 94.47 | 198.38 |
| Training (8 epochs) | 82.59 | 90.36 |
| Validation (8 epochs) | 9.94 | 10.63 |
| Foreground preparation (training + validation) | 0.00 | 96.25 |
| Foreground preparation (test) | 0.00 | 10.78 |
| Test evaluation | 2.65 | 1.37 |

## Limitations

This is one split, and the cat or dog class is given to the model. The masks can cut off details that help tell breeds apart. In the integrated exam pipeline, both the original-image model (`checkpoints/pet_original/`) and the segmented-image model (`checkpoints/pet_masked/`) are executed and written to the output (`<original>, <segmented>`), with an explicit fallback diagnostic flag (`segmented_fallback_used`) if the segmented foreground is ever empty.

## Evidence

### Original photos

![Original training screenshot](original/training_screenshot.png)

![Original validation examples](original/validation_examples.png)

[Training curves](original/training.png) · [Epoch metrics](original/metrics.csv) · [Timing](original/timing.csv) · [Test metrics](original/test_metrics.json)

### Segmented photos

![Segmented training screenshot](segmented/training_screenshot.png)

![Segmented validation examples](segmented/validation_examples.png)

[Training curves](segmented/training.png) · [Epoch metrics](segmented/metrics.csv) · [Timing](segmented/timing.csv) · [Test metrics](segmented/test_metrics.json)
