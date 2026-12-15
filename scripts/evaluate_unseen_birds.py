"""Anchor matching on the 20 unseen test species, through the committed match_anchor.

Usage: python scripts/evaluate_unseen_birds.py [--episodes 100] [--candidates 5] [--seed 42]

Half of the episodes contain one candidate of the anchor's species (expected: its index),
the other half contain none (expected: "No match").
Writes results/unseen_birds/{evaluation.json, evaluation.md}.
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bird_recognition import match_anchor  # noqa: E402


def load(path):
    with Image.open(ROOT / "CVDatasetFall26" / path) as im:
        return np.array(im.convert("RGB"))


def pct(a, b):
    return round(100 * a / b, 2) if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--candidates", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with (ROOT / "splits" / "bird_species.csv").open(encoding="utf-8") as f:
        test_species = {r["subclass"] for r in csv.DictReader(f) if r["species_split"] == "test"}
    with (ROOT / "splits" / "images.csv").open(encoding="utf-8") as f:
        paths = defaultdict(list)
        for r in csv.DictReader(f):
            if r["parent_class"] == "Birds" and r["subclass"] in test_species:
                paths[r["subclass"]].append(r["image_path"])
    species = sorted(paths)
    rng = random.Random(args.seed)

    stats = {"match": [0, 0], "no_match": [0, 0]}      # [correct, total]
    for ep in range(args.episodes):
        positive = ep % 2 == 0
        a = rng.choice(species)
        anchor, same = rng.sample(paths[a], 2)
        others = rng.sample([s for s in species if s != a],
                            args.candidates - 1 if positive else args.candidates)
        cands = [(rng.choice(paths[s]), False) for s in others]
        if positive:
            cands.append((same, True))
        rng.shuffle(cands)
        expected = next((i for i, (_, ok) in enumerate(cands) if ok), "No match")
        got = match_anchor(load(anchor), [load(p) for p, _ in cands])
        key = "match" if positive else "no_match"
        stats[key][0] += got == expected
        stats[key][1] += 1
        if (ep + 1) % 20 == 0:
            print(f"{ep + 1}/{args.episodes}")

    ok = sum(v[0] for v in stats.values())
    total = sum(v[1] for v in stats.values())
    result = {"species": len(species), "episodes": total, "candidates": args.candidates, "seed": args.seed,
              "correct_match_%": pct(*stats["match"]), "correct_no_match_%": pct(*stats["no_match"]),
              "overall_%": pct(ok, total)}
    out = ROOT / "results" / "unseen_birds"
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "evaluation.md").write_text(
        f"| Episodes | Candidates | Correct match % | Correct No match % | Overall % |\n|---:|---:|---:|---:|---:|\n"
        f"| {total} | {args.candidates} | {result['correct_match_%']} | {result['correct_no_match_%']} | {result['overall_%']} |\n",
        encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
