# Part E: Cat and dog breed recognition

## Final models: partial fine-tuning

We started each route from its own frozen-backbone baseline checkpoint. For 10 additional epochs at batch size 16, we used AdamW with learning rates of 0.0001 for EfficientNet-B0 stages 7–8 and 0.0005 for the existing breed head. Earlier stages and BatchNorm running statistics stayed fixed. Input preprocessing, the shared split, and the joint cross-entropy loss were unchanged. We selected each checkpoint by the mean of cat and dog validation macro F1 before running the test. Comparing the selected checkpoints against their baselines confirmed that both unfrozen stages and the head changed, and the frozen tensors did not.

| Route | Best fine-tuning epoch | Training accuracy (cat / dog) | Validation accuracy (cat / dog) | Validation macro F1 (cat / dog; mean) |
| --- | ---: | --- | --- | --- |
| Original | 8 | 100.00% / 100.00% | 93.49% / 94.48% | 93.54% / 94.47%; 94.01% |
| Segmented | 7 | 99.56% / 99.91% | 88.76% / 93.05% | 89.18% / 93.10%; 91.14% |

### Held-out breed recognition (known parent class)

| Route | Animal (images) | Frozen baseline accuracy / macro F1 | Fine-tuned accuracy / macro F1 |
| --- | --- | --- | --- |
| Original | Cat (176) | 89.77% / 89.69% | 88.07% / 87.95% |
| Original | Dog (402) | 96.52% / 96.56% | 96.27% / 96.30% |
| Segmented | Cat (176) | 92.05% / 92.10% | 93.75% / 93.71% |
| Segmented | Dog (402) | 94.03% / 94.06% | 93.03% / 93.09% |

Fine-tuning improved held-out accuracy and macro F1 for segmented cats, but not for the other three groups. The predicted foregrounds were generated with the Part B model and the true parent class; none of the 578 test foregrounds were empty. These scores measure conditional breed recognition, not end-to-end performance with a predicted parent class. The shared test split was also used to report the earlier baseline.

On the RTX 5060 Laptop GPU, the 10 training epochs took 107.42 s (original) and 121.47 s (segmented), with 12.54 s and 15.23 s for validation. Preparing the 5,255 train/validation foregrounds took 108.95 s in the preceding smoke run; the final fit reused that cache. Preparing 578 fresh test foregrounds took 11.77 s. Breed test evaluation took 2.69 s (original) and 1.47 s (segmented).

- Original: [Training curves](original/finetuned/training.png) · [Epoch metrics](original/finetuned/metrics.csv) · [Validation examples](original/finetuned/validation_examples.png) · [Timing](original/finetuned/timing.csv) · [Test metrics](original/finetuned/test_metrics.json)
- Segmented: [Training curves](segmented/finetuned/training.png) · [Epoch metrics](segmented/finetuned/metrics.csv) · [Validation examples](segmented/finetuned/validation_examples.png) · [Timing](segmented/finetuned/timing.csv) · [Test metrics](segmented/finetuned/test_metrics.json)

The exam runner loads both fine-tuned checkpoints. The original and segmented predictions are written in that order, as before. A three-image integration smoke test completed without errors; it is not an end-to-end accuracy estimate.

## Historical baseline: frozen backbone

### Data and method

We trained one model on original photos and another on segmented photos. For the segmented photos we used the masks predicted by the Part B model, kept the animal's original RGB pixels and set the background to black. Both runs used the same [shared split](../../splits/images.csv).

| Split | Cats | Dogs | Total | Share |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,369 | 3,300 | 4,669 | 80.04% |
| Validation | 169 | 417 | 586 | 10.05% |
| Test | 176 | 402 | 578 | 9.91% |

Both models are EfficientNet-B0, starting from the same ImageNet weights. Images are resized to 224 × 224 with ImageNet normalization, and flipped at random during training. We froze the pretrained backbone and trained a new 30-breed layer (9 cat breeds, then 21 dog breeds from [labels.json](../../splits/labels.json)) for 8 epochs with cross-entropy and AdamW (batch size 16, learning rate 0.001, weight decay 0.01, seed 42).

We kept the epoch with the best average of cat and dog macro F1 on validation: epoch 3 for the original model and epoch 6 for the segmented model. The test split was used once, after both models were chosen. The known cat or dog class limits the breed choices. Empty masks were left out of the training loss and counted as wrong answers in every score.

### Results

| Split | Animal | Images | Original accuracy | Original macro F1 | Segmented accuracy | Segmented macro F1 | Empty masks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Cat | 1,369 | 96.49% | 96.53% | 97.52% | 97.65% | 3 |
| Training | Dog | 3,300 | 97.70% | 97.67% | 99.06% | 99.10% | 3 |
| Validation | Cat | 169 | 92.31% | 92.40% | 89.94% | 90.36% | 1 |
| Validation | Dog | 417 | 94.48% | 94.43% | 92.33% | 92.36% | 1 |
| Test | Cat | 176 | 89.77% | 89.69% | 92.05% | 92.10% | 0 |
| Test | Dog | 402 | 96.52% | 96.56% | 94.03% | 94.06% | 0 |

Training scores are from the training pass of the chosen epoch. The original photos scored higher on validation for both animals. On test, the segmented model did better on cats and worse on dogs. In the first dog example below, the original model called an American Bulldog an American Pit Bull Terrier, while the segmented model got it right.

### Timing (seconds)

Both models ran on an NVIDIA GeForce RTX 5060 Laptop GPU with batch size 16.

| Stage | Original | Segmented |
| --- | ---: | ---: |
| Full fit | 94.47 | 198.38 |
| Training (8 epochs) | 82.59 | 90.36 |
| Validation (8 epochs) | 9.94 | 10.63 |
| Foreground preparation (training + validation) | 0.00 | 96.25 |
| Foreground preparation (test) | 0.00 | 10.78 |
| Test evaluation | 2.65 | 1.37 |

### Limitations

This is one split, and the cat or dog class is given to the model. The masks can cut off details that help tell breeds apart. In the integrated exam pipeline, an empty segmented foreground sets `segmented_fallback_used` and sends the original RGB image to the segmented classifier.

### Evidence

#### Original photos

![Original training screenshot](original/training_screenshot.png)

![Original validation examples](original/validation_examples.png)

[Training curves](original/training.png) · [Epoch metrics](original/metrics.csv) · [Timing](original/timing.csv) · [Test metrics](original/test_metrics.json)

#### Segmented photos

![Segmented training screenshot](segmented/training_screenshot.png)

![Segmented validation examples](segmented/validation_examples.png)

[Training curves](segmented/training.png) · [Epoch metrics](segmented/metrics.csv) · [Timing](segmented/timing.csv) · [Test metrics](segmented/test_metrics.json)
