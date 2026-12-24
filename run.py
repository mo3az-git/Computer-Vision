"""Unified examination runner for the Fine-grained Animal Recognition project.

Supports both official examinations cleanly without editing source files:
  - Integrated Test (Exam 1): parent -> segmentation -> bird detection & 195-species
    prototypes (crop + segmented) or cat/dog breeds (original + segmented).
  - Individual Unseen-Bird Test (Exam 2): gallery-free anchor matching in a single
    folder containing `Anchor.<ext>` + N named candidates (or 2-arg explicit mode).

Examples:
    python run.py
    python run.py --mode integrated --integrated-dir path/to/exam_images --integrated-out results/exam1
    python run.py --mode individual --individual-dir path/to/individual_test --individual-out results/exam2
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv" / "Scripts" / "python.exe"
PY = str(VENV) if VENV.exists() else sys.executable


def required_artifacts(need_integrated: bool, need_bird_prototypes: bool, need_bird_matching: bool):
    paths = [
        ROOT / "splits" / "labels.json",
        ROOT / "checkpoints" / "bird_recognition" / "policy.json",
        ROOT / "checkpoints" / "bird_crop" / "best_model.pth",
    ]
    if need_integrated:
        paths.extend([
            ROOT / "checkpoints" / "parent" / "best_model.pth",
            ROOT / "checkpoints" / "segmentation" / "best_model.pth",
            ROOT / "checkpoints" / "detection" / "bird_yolov8n" / "weights" / "best.pt",
            ROOT / "checkpoints" / "pet_original" / "finetuned" / "best_model.pth",
            ROOT / "checkpoints" / "pet_masked" / "finetuned" / "best_model.pth",
            ROOT / "checkpoints" / "bird_masked" / "best_model.pth",
        ])
    if need_bird_prototypes:
        paths.extend([
            ROOT / "checkpoints" / "bird_recognition" / "prototypes_crop.npz",
            ROOT / "checkpoints" / "bird_recognition" / "prototypes_segmented.npz",
        ])
    elif need_bird_matching:
        # Individual anchor matching uses the selected matching route (crop), already listed above.
        pass
    return [p for p in paths if not p.exists()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("all", "integrated", "individual"),
        default="all",
        help="Which examination pipeline(s) to run",
    )
    parser.add_argument(
        "--integrated-dir",
        default="test_images",
        help="Input directory of images for the Integrated Test (Exam 1)",
    )
    parser.add_argument(
        "--integrated-out",
        default=str(Path("results") / "integrated"),
        help="Output directory for Integrated Test results",
    )
    parser.add_argument(
        "--reference-dir",
        default=None,
        help="Optional custom labeled bird reference folder overriding default 195-species prototypes",
    )
    parser.add_argument(
        "--individual-dir",
        default=None,
        help="Input directory for official single-folder Individual Test (contains Anchor.<ext> + N candidates)",
    )
    parser.add_argument(
        "--anchor",
        default=None,
        help="Optional explicit anchor image path (2-arg compatibility mode for Individual Test)",
    )
    parser.add_argument(
        "--candidates-dir",
        default=None,
        help="Optional explicit candidates folder (2-arg compatibility mode for Individual Test)",
    )
    parser.add_argument(
        "--individual-out",
        default=str(Path("results") / "unseen_birds"),
        help="Output directory for Individual Test diagnostics",
    )
    parser.add_argument("--no-open", action="store_true", help="Do not open Explorer windows on Windows")
    parser.add_argument("--no-pause", action="store_true", help="Do not wait for Enter before exiting")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_integrated = args.mode in ("all", "integrated")
    run_individual = args.mode in ("all", "individual")

    has_custom_refs = bool(args.reference_dir or os.environ.get("BIRD_REFERENCE_DIR"))
    missing = required_artifacts(
        need_integrated=run_integrated,
        need_bird_prototypes=run_integrated and not has_custom_refs,
        need_bird_matching=run_individual,
    )
    if missing:
        print("ERROR: Missing required model checkpoints or prototype files:", file=sys.stderr)
        for p in missing:
            print(f"  - {p}", file=sys.stderr)
        return 1

    if run_integrated:
        in_dir = Path(args.integrated_dir)
        if not in_dir.is_absolute():
            in_dir = ROOT / in_dir
        if not in_dir.is_dir():
            print(f"ERROR: Integrated input directory not found: {in_dir}", file=sys.stderr)
            return 1

        out_dir = Path(args.integrated_out)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir

        print("=== Integrated Test ===")
        cmd = [PY, "scripts/test_integrated.py", str(in_dir), str(out_dir)]
        if args.reference_dir:
            cmd.extend(["--reference-dir", args.reference_dir])
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            print(f"ERROR: Integrated Test failed with exit code {proc.returncode}.", file=sys.stderr)
            return proc.returncode

        for txt in sorted(out_dir.glob("*/*.txt")):
            if txt.parent.name == txt.stem:
                print(f"--- {txt.parent.name}\n{txt.read_text(encoding='utf-8')}", end="")

        if sys.platform == "win32" and not args.no_open and sys.stdout.isatty() and out_dir.exists():
            try:
                os.startfile(out_dir)
            except OSError:
                pass

    if run_individual:
        ind_out = Path(args.individual_out)
        if not ind_out.is_absolute():
            ind_out = ROOT / ind_out

        cmd = None
        if args.individual_dir:
            ind_dir = Path(args.individual_dir)
            if not ind_dir.is_absolute():
                ind_dir = ROOT / ind_dir
            if not ind_dir.is_dir():
                print(f"ERROR: Individual input directory not found: {ind_dir}", file=sys.stderr)
                return 1
            cmd = [PY, "scripts/test_unseen_birds.py", str(ind_dir), "--output-dir", str(ind_out)]
        elif args.anchor or args.candidates_dir:
            if not (args.anchor and args.candidates_dir):
                print("ERROR: Both --anchor and --candidates-dir must be provided together.", file=sys.stderr)
                return 1
            cmd = [PY, "scripts/test_unseen_birds.py", args.anchor, args.candidates_dir, "--output-dir", str(ind_out)]
        elif (ROOT / "individual_test").is_dir():
            cmd = [PY, "scripts/test_unseen_birds.py", str(ROOT / "individual_test"), "--output-dir", str(ind_out)]
        elif (ROOT / "anchor.jpg").is_file() and (ROOT / "anchor_images").is_dir():
            cmd = [PY, "scripts/test_unseen_birds.py", "anchor.jpg", "anchor_images", "--output-dir", str(ind_out)]
        else:
            if args.mode == "individual":
                print(
                    "ERROR: No individual test folder found. Pass --individual-dir <folder>.",
                    file=sys.stderr,
                )
                return 1

        if cmd is not None:
            print("\n=== Unseen-Bird Individual Test ===")
            proc = subprocess.run(cmd, cwd=ROOT)
            if proc.returncode != 0:
                print(f"ERROR: Individual Test failed with exit code {proc.returncode}.", file=sys.stderr)
                return proc.returncode

    should_pause = (
        not args.no_pause
        and sys.stdin is not None
        and sys.stdin.isatty()
        and len(sys.argv) == 1
    )
    if should_pause:
        try:
            input("\nPress Enter to close...")
        except EOFError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
