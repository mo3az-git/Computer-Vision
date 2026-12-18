"""Independent cat/dog end-to-end evaluation on the shared test split.

Usage: python scripts/evaluate_end_to_end.py [--per-group N] [--seed 42]

Bird recognition used all valid base-species images in the final training run.
Do not report shared base-bird test rows as independent recognition data.
Use training/evaluate_bird_fewshot.py (or notebooks/bird_recognition/03-final-few-shot-test.ipynb)
for unseen-species bird metrics and test_integrated.py for raw-image bird smoke tests
with explicitly labeled references via BIRD_REFERENCE_DIR.
Writes results/end_to_end/{summary.json, summary.md, predictions.csv}.
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_integrated import ROOT, predict_image  # noqa: E402


def pct(a, b):
    return round(100 * a / b, 2) if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=0, help="0 = every test image")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with (ROOT / "splits" / "bird_species.csv").open(encoding="utf-8") as f:
        species_split = {r["subclass"]: r["species_split"] for r in csv.DictReader(f)}
    with (ROOT / "splits" / "images.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test" and r["parent_class"] in ("Cats", "Dogs")]

    groups = defaultdict(list)
    for r in rows:
        if r["parent_class"] == "Birds":
            kind = "Bird-base" if species_split.get(r["subclass"]) == "base" else "Bird-unseen"
        else:
            kind = r["parent_class"][:-1]
        groups[kind].append(r)
    rng = random.Random(args.seed)
    chosen = []
    for kind in sorted(groups):
        items = groups[kind]
        if args.per_group:
            items = rng.sample(items, min(args.per_group, len(items)))
        chosen += [(kind, r) for r in items]
    print({k: len([1 for kk, _ in chosen if kk == k]) for k in groups})

    records, start = [], time.time()
    for i, (kind, r) in enumerate(chosen, 1):
        rec = {"image_path": r["image_path"], "group": kind, "truth_parent": r["parent_class"][:-1],
               "truth_subclass": r["subclass"], "parent": "", "prediction": "",
               "crop_prediction": "", "segmented_prediction": "", "error": "", "seconds": 0.0}
        t0 = time.perf_counter()
        try:
            with Image.open(ROOT / "CVDatasetFall26" / r["image_path"]) as im:
                image = np.array(im.convert("RGB"))
            res = predict_image(image)
            rec.update(parent=res["parent"], prediction=res["label"],
                       crop_prediction=res["crop_prediction"],
                       segmented_prediction=res["segmented_prediction"])
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["seconds"] = time.perf_counter() - t0
        records.append(rec)
        if i % 100 == 0:
            print(f"{i}/{len(chosen)}  {time.time() - start:.0f}s")

    out = ROOT / "results" / "end_to_end"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    by = defaultdict(list)
    for rec in records:
        by[rec["group"]].append(rec)
    summary = {"images": len(records), "errors": sum(bool(r["error"]) for r in records),
               "avg_seconds_per_image": round(sum(r["seconds"] for r in records) / len(records), 3),
               "parent_accuracy_all_%": pct(sum(r["parent"] == r["truth_parent"] for r in records), len(records)),
               "groups": {}}
    closed_ok = closed_n = 0
    for kind, items in sorted(by.items()):
        n = len(items)
        g = {"images": n, "parent_accuracy_%": pct(sum(r["parent"] == r["truth_parent"] for r in items), n)}
        if kind == "Bird-unseen":
            g["selected_route_rejected_as_Unknown_%"] = pct(sum(r["prediction"] == "Unknown" for r in items), n)
            g["crop_rejected_as_Unknown_%"] = pct(sum(r["crop_prediction"] == "Unknown" for r in items), n)
            g["segmented_rejected_as_Unknown_%"] = pct(sum(r["segmented_prediction"] == "Unknown" for r in items), n)
        else:
            ok = sum(r["parent"] == r["truth_parent"] and r["prediction"] == r["truth_subclass"] for r in items)
            g["end_to_end_correct_%"] = pct(ok, n)
            g["subclass_correct_when_parent_correct_%"] = pct(
                ok, sum(r["parent"] == r["truth_parent"] for r in items))
            closed_ok, closed_n = closed_ok + ok, closed_n + n
            if kind == "Bird-base":
                g["crop_route_correct_%"] = pct(sum(r["crop_prediction"] == r["truth_subclass"] for r in items), n)
                g["segmented_route_correct_%"] = pct(sum(r["segmented_prediction"] == r["truth_subclass"] for r in items), n)
                g["selected_route_Unknown_%"] = pct(sum(r["prediction"] == "Unknown" for r in items), n)
        summary["groups"][kind] = g
    summary["overall_end_to_end_%_known_classes"] = pct(closed_ok, closed_n)
    summary["note"] = ("Independent pet evaluation only. End-to-end correct = parent and subclass both correct. "
                       "Final bird metrics are reported in reports/bird_recognition/section.md on held-out species.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = ["| Group | Images | Parent acc. % | Metric |", "|---|---:|---:|---|"]
    for kind, g in summary["groups"].items():
        extra = "; ".join(f"{k.replace('_%', '')}: {v}%" for k, v in g.items()
                          if k not in ("images", "parent_accuracy_%"))
        md.append(f"| {kind} | {g['images']} | {g['parent_accuracy_%']} | {extra} |")
    md.append(f"\nOverall end-to-end accuracy (known classes): **{summary['overall_end_to_end_%_known_classes']}%** "
              f"over {closed_n} images. Errors: {summary['errors']}. "
              f"Average {summary['avg_seconds_per_image']} s per image.")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
