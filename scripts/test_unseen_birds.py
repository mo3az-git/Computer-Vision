"""Individual Unseen-Bird Examination Script (Exam 2).

Supports two invocation modes:
1. Official single-folder mode:
       python scripts/test_unseen_birds.py <input_dir> [--output-dir <dir>]
   Automatically locates `Anchor.<ext>` (case-insensitive) inside `<input_dir>`,
   excludes it from the candidates, and compares it against all remaining images
   whose filenames without extensions represent their class names.

2. Legacy explicit-anchor mode (backwards compatible):
       python scripts/test_unseen_birds.py <anchor_image> <candidates_dir> [--output-dir <dir>]

Prints and saves full similarity diagnostics to `<output_dir>/result.txt` and
`<output_dir>/diagnostics.json` (default: `results/unseen_birds/`).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bird_recognition import match_anchor_detailed  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def safe_load_rgb(path: Path):
    """Load an image as uint8 RGB NumPy array; return None on corruption/failure."""
    try:
        with Image.open(path) as im:
            return np.array(im.convert("RGB"))
    except Exception:
        return None


def resolve_inputs(primary: Path, secondary: Path | None):
    """Resolve anchor Path and candidate Paths for single-folder or two-arg mode."""
    if secondary is not None:
        if not primary.is_file() or primary.suffix.lower() not in EXTS:
            raise FileNotFoundError(f"Anchor image file not found or unsupported: {primary}")
        if not secondary.is_dir():
            raise FileNotFoundError(f"Candidate images directory not found: {secondary}")
        candidates = sorted(
            p for p in secondary.iterdir()
            if p.is_file() and p.suffix.lower() in EXTS and p.resolve() != primary.resolve()
        )
        return primary, candidates

    if not primary.is_dir():
        raise FileNotFoundError(f"Individual test input directory not found: {primary}")

    all_images = sorted(
        p for p in primary.iterdir()
        if p.is_file() and p.suffix.lower() in EXTS
    )
    if not all_images:
        raise ValueError(f"No supported image files found in {primary}")

    anchors = [p for p in all_images if p.stem.lower() == "anchor"]
    if not anchors:
        raise FileNotFoundError(
            f"No Anchor.<ext> file found in {primary} "
            f"(expected filename stem 'Anchor', case-insensitive)."
        )
    if len(anchors) > 1:
        names = ", ".join(a.name for a in anchors)
        raise ValueError(
            f"Multiple ambiguous Anchor files found in {primary}: {names}"
        )

    anchor = anchors[0]
    candidates = [p for p in all_images if p.resolve() != anchor.resolve()]
    return anchor, candidates


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_path",
        help="Examination input folder (single-folder mode) or anchor image path (2-arg mode)",
    )
    parser.add_argument(
        "candidates_dir",
        nargs="?",
        default=None,
        help="Optional candidate folder when passing an explicit anchor image as first argument",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "unseen_birds"),
        help="Output folder for result.txt and diagnostics.json",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    primary = Path(args.input_path)
    secondary = Path(args.candidates_dir) if args.candidates_dir else None

    try:
        anchor_path, candidate_paths = resolve_inputs(primary, secondary)
    except Exception as exc:
        msg = f"ERROR: {exc}"
        print(msg, file=sys.stderr)
        (out_dir / "result.txt").write_text("ERROR\n", encoding="utf-8")
        (out_dir / "diagnostics.json").write_text(
            json.dumps({"error": str(exc), "decision": "ERROR"}, indent=2),
            encoding="utf-8",
        )
        sys.exit(1)

    if not candidate_paths:
        msg = f"ERROR: Anchor {anchor_path.name} found, but no candidate images exist."
        print(msg, file=sys.stderr)
        (out_dir / "result.txt").write_text("No match\n", encoding="utf-8")
        (out_dir / "diagnostics.json").write_text(
            json.dumps(
                {
                    "anchor_file": anchor_path.name,
                    "num_supplied_candidates": 0,
                    "num_valid_candidates": 0,
                    "decision": "No match",
                    "error": "No candidate images supplied",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        sys.exit(1)

    anchor_rgb = safe_load_rgb(anchor_path)
    if anchor_rgb is None:
        msg = f"ERROR: Failed to decode anchor image: {anchor_path}"
        print(msg, file=sys.stderr)
        (out_dir / "result.txt").write_text("No match\n", encoding="utf-8")
        (out_dir / "diagnostics.json").write_text(
            json.dumps(
                {
                    "anchor_file": anchor_path.name,
                    "num_supplied_candidates": len(candidate_paths),
                    "num_valid_candidates": 0,
                    "decision": "No match",
                    "error": "Anchor image could not be decoded",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        sys.exit(1)

    candidate_arrays = [safe_load_rgb(p) for p in candidate_paths]
    details = match_anchor_detailed(anchor_rgb, candidate_arrays)

    best_idx = details["best_index"]
    best_class = candidate_paths[best_idx].stem if best_idx is not None else None
    best_file = candidate_paths[best_idx].name if best_idx is not None else None

    if details["decision"] == "No match":
        answer = "No match"
    else:
        answer = candidate_paths[details["decision"]].stem

    diagnostics = {
        "anchor_file": anchor_path.name,
        "route": details["route"],
        "anchor_valid": details["anchor_valid"],
        "num_supplied_candidates": len(candidate_paths),
        "num_valid_candidates": details["num_valid_candidates"],
        "best_candidate_class": best_class,
        "best_candidate_file": best_file,
        "best_score": details["best_score"],
        "applied_threshold": details["threshold"],
        "decision": answer,
        "reason": details["reason"],
        "candidate_scores": [
            {
                "candidate_class": p.stem,
                "filename": p.name,
                "score": details["scores"].get(idx),
            }
            for idx, p in enumerate(candidate_paths)
        ],
    }

    (out_dir / "result.txt").write_text(answer + "\n", encoding="utf-8")
    (out_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8",
    )

    print(f"Anchor file: {anchor_path.name} (route={details['route']}, anchor_valid={details['anchor_valid']})")
    print(f"Candidates: {len(candidate_paths)} supplied, {details['num_valid_candidates']} valid")
    if best_class is not None:
        thresh_str = f"{details['threshold']:.4f}" if details["threshold"] is not None else "N/A"
        print(f"Best candidate: {best_class} ({best_file}) | cosine={details['best_score']:.4f} | threshold={thresh_str}")
    else:
        print(f"Best candidate: None ({details['reason']})")
    print(f"Result: {answer}")


if __name__ == "__main__":
    main()
