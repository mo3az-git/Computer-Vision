"""Usage: python anchor_test.py <anchor_image> <images_dir>"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from bird_recognition import match_anchor

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))

def main(anchor, folder):
    paths = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in EXTS and p.resolve() != Path(anchor).resolve())
    result = match_anchor(load(anchor), [load(p) for p in paths])
    print("No match" if result == "No match" else f"Best match: {paths[result].name}")

if __name__ == "__main__":
    main(*sys.argv[1:3])
