# region imports and configuration

"""Final unseen-species evaluation and policy export for bird few-shot recognition (member 4).

Mirrors notebooks/bird_recognition/03-final-few-shot-test.ipynb:
  - Evaluates frozen crop and segmented checkpoints on the common valid validation/test splits.
  - Calibrates anchor matching thresholds (N=2, 10, 15) on validation only; N=5 reuses 5-way 1-shot.
  - Evaluates frozen open_accuracy and h_score thresholds on unseen test species (no test tuning).
  - Measures GPU/CPU encoding & matching latency and exports policy.json, CSVs, JSONs, and score archives.

Example:
    python training/evaluate_bird_fewshot.py --views-root prepared_bird_views --output-dir runs/bird_evaluation_final
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bird_model import SiameseNetwork  # noqa: E402

SEED = 42
ROUTES = ("crop", "segmented")
ROUTE_FOLDERS = {
    "crop": "bird_crop",
    "segmented": "bird_masked",
}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SHOT_OPTIONS = [1, 5]
EXTRA_CANDIDATE_COUNTS = [2, 10, 15]

# endregion

# region dataset and embedding extraction


class EvaluationDataset(Dataset):

    def __init__(self, rows, views_root, transform):

        assert rows["view_valid"].all()
        self.rows = rows.reset_index(drop=True)
        self.views_root = views_root
        self.transform = transform

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        image_path = self.views_root / self.rows.iloc[index]["view_path"]

        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))

        return tensor, index


@torch.no_grad()
def extract_embeddings(model, loader, device, embedding_size):

    model.eval()

    embeddings = np.empty((len(loader.dataset), embedding_size), dtype=np.float32)
    seen = np.zeros(len(loader.dataset), dtype=bool)

    for images, indices in loader:
        features = model(images.to(device, non_blocking=True)).float().cpu().numpy()
        index_array = indices.numpy()
        embeddings[index_array] = features
        seen[index_array] = True

    if not seen.all() or not np.isfinite(embeddings).all():
        raise RuntimeError("Missing or non-finite model embeddings; check numerical stability.")

    return embeddings

# endregion

# region episodes and anchor matching evaluation


def generate_episodes(rows, n_way=5, n_query=5, n_episodes=200, seed=SEED):

    rng = random.Random(seed)
    species_indices = {}

    for species_name, group in rows.groupby("subclass"):
        species_indices[species_name] = group.index.tolist()

    species = list(species_indices)
    max_shot = max(SHOT_OPTIONS)
    episodes = []

    for _ in range(n_episodes):
        selected = rng.sample(species, n_way)
        support = []
        queries = []
        unknown = []

        for name in selected:
            samples = rng.sample(species_indices[name], max_shot + n_query)
            support.append(samples[:max_shot])
            queries.append(samples[max_shot:])

        remaining = [name for name in species if name not in selected]

        for name in rng.sample(remaining, n_way):
            unknown.extend(rng.sample(species_indices[name], n_query))

        episodes.append({
            "support": np.array(support),
            "queries": np.array(queries),
            "unknown": np.array(unknown),
        })

    return episodes


def evaluate_episodes(embeddings, episodes, shot, n_way=5, n_query=5):

    known_scores = []
    known_correct = []
    unknown_scores = []

    for episode in episodes:
        support = embeddings[episode["support"][:, :shot]]
        queries = embeddings[episode["queries"].flatten()]
        unknown = embeddings[episode["unknown"]]
        labels = np.repeat(np.arange(n_way), n_query)

        prototypes = support.mean(axis=1)
        norms = np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
        prototypes = prototypes / norms

        similarities = queries @ prototypes.T
        predictions = similarities.argmax(axis=1)
        scores = similarities.max(axis=1)

        known_scores.extend(scores)
        known_correct.extend((predictions == labels) & np.isfinite(scores))
        unknown_scores.extend((unknown @ prototypes.T).max(axis=1))

    return (
        np.array(known_scores),
        np.array(known_correct),
        np.array(unknown_scores),
    )


def generate_matching_trials(rows, candidate_count, match_trials=1000, seed=SEED):

    rng = random.Random(seed + candidate_count)
    groups = {}

    for species_name, group in rows.groupby("subclass"):
        groups[species_name] = group.index.tolist()

    species = list(groups)
    assert candidate_count < len(species)

    trials = []

    for _ in range(match_trials):
        target_species = rng.choice(species)
        anchor, positive = rng.sample(groups[target_species], 2)

        other_species = [name for name in species if name != target_species]
        chosen_others = rng.sample(other_species, candidate_count)

        negatives = []

        for name in chosen_others:
            negatives.append(rng.choice(groups[name]))

        target_index = rng.randrange(candidate_count)
        candidates = negatives.copy()
        candidates[target_index] = positive

        trials.append({
            "anchor": anchor,
            "candidates": candidates,
            "target": target_index,
            "unknown_candidates": negatives,
        })

    return trials


def evaluate_matching(embeddings, trials):

    anchor_indices = [trial["anchor"] for trial in trials]
    candidate_indices = np.asarray([trial["candidates"] for trial in trials])
    unknown_indices = np.asarray([trial["unknown_candidates"] for trial in trials])
    targets = np.asarray([trial["target"] for trial in trials])

    anchors = embeddings[anchor_indices]
    candidates = embeddings[candidate_indices]
    unknown = embeddings[unknown_indices]

    similarities = np.einsum("tnd,td->tn", candidates, anchors)
    unknown_similarities = np.einsum("tnd,td->tn", unknown, anchors)

    return (
        similarities.max(axis=1),
        similarities.argmax(axis=1) == targets,
        unknown_similarities.max(axis=1),
    )

# endregion

# region threshold calibration and metrics


def score_at_threshold(known_scores, known_correct, unknown_scores, threshold):

    known = np.asarray(known_scores)
    correct = np.asarray(known_correct)
    unknown = np.asarray(unknown_scores)

    accepted = known >= threshold
    known_recognition = float(100 * np.mean(accepted & correct))
    unknown_rejection = float(100 * np.mean(unknown < threshold))

    if known_recognition + unknown_rejection > 0:
        h_score = 2 * known_recognition * unknown_rejection / (known_recognition + unknown_rejection)
    else:
        h_score = 0.0

    binary_labels = np.r_[np.ones(len(known)), np.zeros(len(unknown))]
    all_scores = np.r_[known, unknown]

    return {
        "threshold": float(threshold),
        "closed_accuracy": float(100 * correct.mean()),
        "known_recognition": known_recognition,
        "unknown_rejection": unknown_rejection,
        "open_accuracy": (known_recognition + unknown_rejection) / 2,
        "h_score": h_score,
        "gap": abs(known_recognition - unknown_rejection),
        "false_rejection": float(100 * np.mean(~accepted)),
        "wrong_known_accepted": float(100 * np.mean(accepted & ~correct)),
        "false_acceptance": 100 - unknown_rejection,
        "roc_auc": float(roc_auc_score(binary_labels, all_scores)),
        "known_queries": len(known),
        "unknown_queries": len(unknown),
    }


def calibrate_validation(scores, criterion):

    known_scores, known_correct, unknown_scores = scores
    thresholds = np.linspace(-1, 1, 2001)

    sorted_correct = np.sort(known_scores[known_correct])
    sorted_unknown = np.sort(unknown_scores)

    known_rate = (
        (len(sorted_correct) - np.searchsorted(sorted_correct, thresholds, side="left"))
        / len(known_scores)
        * 100
    )
    unknown_rate = np.searchsorted(sorted_unknown, thresholds, side="left") / len(unknown_scores) * 100

    h_values = np.divide(
        2 * known_rate * unknown_rate,
        known_rate + unknown_rate,
        out=np.zeros_like(known_rate),
        where=(known_rate + unknown_rate) > 0,
    )

    if criterion == "h_score":
        values = h_values
    else:
        values = (known_rate + unknown_rate) / 2

    best_index = int(np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-10))[-1])

    return float(thresholds[best_index])


def valid_flags(manifest):

    flags = manifest["view_valid"].astype(str).str.lower()
    assert flags.isin(["true", "false", "1", "0"]).all(), "Unexpected view_valid values"

    return flags.isin(["true", "1"])


def resolve_route_folder(models_dir, route):

    direct = models_dir / route

    if direct.is_dir():
        return direct

    mapped = models_dir / ROUTE_FOLDERS[route]

    if mapped.is_dir():
        return mapped

    raise FileNotFoundError(f"Could not locate {route} checkpoint folder under {models_dir}")

# endregion

# region main entry point


def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--views-root",
        required=True,
        help="folder with prepared crop/ and segmented/ views"
    )
    parser.add_argument(
        "--models-dir",
        default=str(ROOT / "checkpoints")
    )
    parser.add_argument(
        "--output-dir",
        default="runs/bird_evaluation_final"
    )
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--embedding-size", type=int, default=128)
    parser.add_argument("--n-way", type=int, default=5)
    parser.add_argument("--n-query", type=int, default=5)
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--match-trials", type=int, default=1000)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    views_root = Path(args.views_root)
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifests = {}

    for route in ROUTES:
        manifests[route] = pd.read_csv(views_root / route / "manifest.csv")

    keys = ["image_path", "subclass", "species_split", "split"]
    assert manifests["crop"][keys].equals(manifests["segmented"][keys]), "Manifest alignment mismatch"
    assert manifests["crop"]["image_path"].is_unique

    sets = {}
    coverage = []

    base_mask = manifests["crop"]["species_split"] == "base"
    base_species = set(manifests["crop"].loc[base_mask, "subclass"])

    for split in ["val", "test"]:
        split_mask = (manifests["crop"]["species_split"] == split) & (manifests["crop"]["split"] == split)
        common = split_mask & valid_flags(manifests["crop"]) & valid_flags(manifests["segmented"])
        sets[split] = {}

        for route, manifest in manifests.items():
            rows = manifest.loc[common].reset_index(drop=True).copy()
            rows["view_valid"] = True

            missing = [path for path in rows["view_path"] if not (views_root / path).is_file()]
            assert not missing, f"Missing {route} view files"
            assert not base_species.intersection(rows["subclass"])
            assert rows["subclass"].nunique() == 20, f"{split}: expected 20 unseen species"

            sets[split][route] = rows
            route_valid_count = int((split_mask & valid_flags(manifest)).sum())

            coverage.append({
                "split": split,
                "route": route,
                "total": int(split_mask.sum()),
                "route_valid": route_valid_count,
                "common_valid": len(rows),
                "excluded": int(split_mask.sum()) - len(rows),
                "species": rows["subclass"].nunique(),
            })

    pd.DataFrame(coverage).to_csv(output_dir / "coverage.csv", index=False)

    eval_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    trained_models = {}
    saved = {}
    val_mean_open = {}
    epochs = {}

    for route in ROUTES:
        folder = resolve_route_folder(models_dir, route)
        meta = json.loads((folder / "best_results.json").read_text(encoding="utf-8"))
        calibration = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))

        epochs[route] = int(meta["epoch"])
        val_mean_open[route] = float(meta["mean_open_accuracy"])

        model = SiameseNetwork(args.embedding_size)
        state_dict = torch.load(
            folder / "best_model.pth",
            map_location="cpu",
            weights_only=True
        )
        model.load_state_dict(state_dict, strict=True)

        trained_models[route] = model.to(device).eval().requires_grad_(False)
        saved[route] = {}

        for shot in SHOT_OPTIONS:
            saved[route][shot] = {
                "open_accuracy": float(meta["validation"][str(shot)]["threshold"]),
                "h_score": float(calibration["thresholds"][str(shot)]),
            }

    def sync():

        if device.type == "cuda":
            torch.cuda.synchronize()

    def timed_extract(route, split):

        loader = DataLoader(
            EvaluationDataset(sets[split][route], views_root, eval_transform),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        sync()
        start = time.perf_counter()
        embeddings = extract_embeddings(
            trained_models[route],
            loader,
            device,
            args.embedding_size
        )
        sync()
        seconds = time.perf_counter() - start

        timing = {
            "route": route,
            "split": split,
            "images": len(embeddings),
            "encoding_seconds": seconds,
            "images_per_second": len(embeddings) / seconds,
            "device": str(device),
        }

        return embeddings, timing

    val_episodes = generate_episodes(
        sets["val"]["crop"],
        args.n_way,
        args.n_query,
        args.n_episodes,
        args.seed
    )

    val_trials = {}

    for candidate_count in EXTRA_CANDIDATE_COUNTS:
        val_trials[candidate_count] = generate_matching_trials(
            sets["val"]["crop"],
            candidate_count,
            args.match_trials,
            args.seed
        )

    policies = {}
    validation_records = []
    timings = []

    for route in ROUTES:
        embeddings, timing = timed_extract(route, "val")
        timings.append(timing)

        policies[route] = {
            "few_shot": saved[route],
            "anchor": {5: saved[route][1].copy()},
        }

        for shot in SHOT_OPTIONS:
            scores = evaluate_episodes(
                embeddings,
                val_episodes,
                shot,
                args.n_way,
                args.n_query
            )

            for criterion, threshold in saved[route][shot].items():
                metrics = score_at_threshold(*scores, threshold)
                validation_records.append({
                    "route": route,
                    "protocol": "few_shot",
                    "n": 5,
                    "shot": shot,
                    "criterion": criterion,
                    **metrics,
                })

        for candidate_count in EXTRA_CANDIDATE_COUNTS:
            scores = evaluate_matching(embeddings, val_trials[candidate_count])
            policies[route]["anchor"][candidate_count] = {}

            for criterion in ["open_accuracy", "h_score"]:
                threshold = calibrate_validation(scores, criterion)
                policies[route]["anchor"][candidate_count][criterion] = threshold

                metrics = score_at_threshold(*scores, threshold)
                validation_records.append({
                    "route": route,
                    "protocol": "anchor",
                    "n": candidate_count,
                    "shot": 1,
                    "criterion": criterion,
                    **metrics,
                })

    pd.DataFrame(validation_records).to_csv(
        output_dir / "validation_calibration.csv",
        index=False
    )
    (output_dir / "frozen_thresholds.json").write_text(
        json.dumps(policies, indent=2),
        encoding="utf-8"
    )

    test_episodes = generate_episodes(
        sets["test"]["crop"],
        args.n_way,
        args.n_query,
        args.n_episodes,
        args.seed
    )

    test_trials = {}

    for candidate_count in EXTRA_CANDIDATE_COUNTS:
        test_trials[candidate_count] = generate_matching_trials(
            sets["test"]["crop"],
            candidate_count,
            args.match_trials,
            args.seed
        )

    test_records = []

    for route in ROUTES:
        embeddings, timing = timed_extract(route, "test")
        timings.append(timing)

        for shot in SHOT_OPTIONS:
            start = time.perf_counter()
            scores = evaluate_episodes(
                embeddings,
                test_episodes,
                shot,
                args.n_way,
                args.n_query
            )
            matching_seconds = time.perf_counter() - start

            timings.append({
                "route": route,
                "split": "test",
                "protocol": "few_shot",
                "n": 5,
                "shot": shot,
                "matching_seconds": matching_seconds,
                "queries": len(scores[0]) + len(scores[2]),
            })

            for criterion, threshold in policies[route]["few_shot"][shot].items():
                metrics = score_at_threshold(*scores, threshold)
                test_records.append({
                    "route": route,
                    "protocol": "few_shot",
                    "n": 5,
                    "shot": shot,
                    "criterion": criterion,
                    **metrics,
                })

        for candidate_count in EXTRA_CANDIDATE_COUNTS:
            start = time.perf_counter()
            scores = evaluate_matching(embeddings, test_trials[candidate_count])
            matching_seconds = time.perf_counter() - start

            timings.append({
                "route": route,
                "split": "test",
                "protocol": "anchor",
                "n": candidate_count,
                "shot": 1,
                "matching_seconds": matching_seconds,
                "queries": len(scores[0]) + len(scores[2]),
            })

            for criterion, threshold in policies[route]["anchor"][candidate_count].items():
                metrics = score_at_threshold(*scores, threshold)
                test_records.append({
                    "route": route,
                    "protocol": "anchor",
                    "n": candidate_count,
                    "shot": 1,
                    "criterion": criterion,
                    **metrics,
                })

    test_df = pd.DataFrame(test_records)
    test_df.to_csv(output_dir / "test_comparison.csv", index=False)

    anchor_df = test_df.loc[test_df["shot"] == 1].copy()
    anchor_df = anchor_df.sort_values(["route", "criterion", "n"])
    anchor_df.to_csv(output_dir / "matching_comparison.csv", index=False)

    pd.DataFrame(timings).to_csv(output_dir / "inference_times.csv", index=False)
    (output_dir / "test_results.json").write_text(
        test_df.to_json(orient="records", indent=2),
        encoding="utf-8"
    )

    if val_mean_open["crop"] >= val_mean_open["segmented"]:
        selected_route = "crop"
    else:
        selected_route = "segmented"

    policy = {
        "selected_route": selected_route,
        "matching_route": selected_route,
        "architecture": "resnet18",
        "pretrained": False,
        "image_size": args.image_size,
        "embedding_size": args.embedding_size,
        "mean": MEAN,
        "std": STD,
        "similarity": "cosine",
        "accept_rule": "score >= threshold",
        "criterion": "h_score",
        "checkpoint_epochs": epochs,
        "validation_mean_open_accuracy": val_mean_open,
        "selection_metric": "mean_open_accuracy",
        "tie_break": "crop",
        "seed": args.seed,
        "no_match_threshold": policies[selected_route]["anchor"][5]["h_score"],
        "unknown_label": "Unknown",
        "no_match_label": "No match",
        "thresholds": policies,
        "anchor_candidate_counts": [2, 5, 10, 15],
        "reference_requirement": "Prepared RGB views. Named subclass integration requires labeled references via BIRD_REFERENCE_DIR.",
        "calibration_split": "validation only",
    }

    (output_dir / "policy.json").write_text(
        json.dumps(policy, indent=2) + "\n",
        encoding="utf-8"
    )

    for route in ROUTES:
        dest = output_dir / route
        dest.mkdir(exist_ok=True)
        threshold_payload = {
            "criterion": "h_score",
            "thresholds": policies[route]["anchor"],
        }
        (dest / "matching_thresholds.json").write_text(
            json.dumps(threshold_payload, indent=2),
            encoding="utf-8"
        )

    summary_columns = [
        "route",
        "protocol",
        "n",
        "shot",
        "criterion",
        "open_accuracy",
        "h_score",
        "roc_auc",
    ]
    print(test_df[summary_columns].to_string(index=False))


if __name__ == "__main__":
    main()

# endregion
