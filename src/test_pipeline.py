"""Usage: python test_pipeline.py <images_dir> <output_dir>"""
import sys, time
from pathlib import Path
import numpy as np
from PIL import Image

from parent_classifier import predict_parent
from segmentation import segment_animal
from bird_detection import detect_bird
from pet_recognition import predict_breed
from bird_recognition import recognize_bird

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# mask ids 0..3: background, bird, cat, dog
COLORS = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)

def process(path, out):
    with Image.open(path) as im:
        image = np.array(im.convert("RGB"))
    animal = predict_parent(image)                    # "Bird" | "Cat" | "Dog"
    mask, foreground = segment_animal(image, animal)
    Image.fromarray(COLORS[mask]).save(out / f"{path.stem}_mask.png")

    if animal == "Bird":
        found, _, crop, vis = detect_bird(image)
        Image.fromarray(vis).save(out / f"{path.stem}_detection.png")
        # recognize_bird returns "Unknown" for a missing crop or an all-black view
        label = (f"detection: {recognize_bird(crop, 'crop')}, "
                 f"segmentation: {recognize_bird(foreground, 'segmented')}")
    else:
        if not foreground.any():
            print(f"WARNING {path.name}: empty foreground, using full image")
            foreground = image
        label = predict_breed(foreground, animal)

    (out / f"{path.stem}.txt").write_text(f"{animal}\n{label}\n", encoding="utf-8")

def main(src, dst):
    out = Path(dst)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(src).iterdir() if p.suffix.lower() in EXTS)
    start = time.time()
    for p in files:
        try:
            process(p, out)
        except Exception as e:
            print(f"ERROR {p.name}: {e}")
    print(f"{len(files)} images in {time.time() - start:.1f}s")

if __name__ == "__main__":
    main(*sys.argv[1:3])
