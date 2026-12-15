"""Individual exam script.

Usage: python scripts/test_unseen_birds.py <anchor_image> <images_dir>

Compares the anchor with every candidate image and prints the matching file name or
"No match". The result is also saved to results/unseen_birds/result.txt.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bird_recognition import match_anchor  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def main(anchor, folder):
    anchor = Path(anchor)
    paths = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in EXTS and p.resolve() != anchor.resolve())
    index = match_anchor(load(anchor), [load(p) for p in paths])
    answer = "No match" if index == "No match" else paths[index].name
    out = ROOT / "results" / "unseen_birds"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.txt").write_text(answer + "\n", encoding="utf-8")
    print(f"Anchor: {anchor.name}\nCandidates: {len(paths)}\nResult: {answer}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
