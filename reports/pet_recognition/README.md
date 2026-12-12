# Pet breed recognition (Part E)

The write-up is in [section.md](section.md). The exam uses `predict_breed(foreground_rgb, parent_class)` from `src/pet_recognition.py`, which loads `checkpoints/pet_masked/best_model.pth` on the CPU.

## Run

From the repo root, with the project environment and `checkpoints/segmentation/best_model.pth` from Part B in place:

```sh
.venv/bin/python training/train_pet_breeds.py fit original
.venv/bin/python training/train_pet_breeds.py fit segmented
.venv/bin/python training/train_pet_breeds.py test
```

Each fit trains for 8 epochs, keeps the best validation epoch in `checkpoints/pet_original/` or `checkpoints/pet_masked/`, and writes `metrics.csv`, `timing.csv`, `training.png` and `validation_examples.png` here. `test` scores both models on the test split and writes `test_metrics.json`. Add `--device cpu` if there is no GPU. Segmented photos are saved once in `.pet_breed_cache/` and reused; delete that folder if the Part B model changes.
