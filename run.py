"""Press Run in the project root: integrated test on test_images, then the unseen-bird test."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv" / "Scripts" / "python.exe"
PY = str(VENV) if VENV.exists() else sys.executable   # own venv if present, else the current Python
OUT = ROOT / "results" / "integrated"

shutil.rmtree(OUT, ignore_errors=True)                # results of the previous run

print("=== Integrated test ===")
cmd = [PY, "scripts/test_integrated.py", "test_images"]
if not os.environ.get("BIRD_REFERENCE_DIR"):
    if (ROOT / "bird_references").is_dir():
        cmd.extend(["--reference-dir", "bird_references"])
    else:
        print("Note: BIRD_REFERENCE_DIR is not set; bird images in test_images/ require labeled references.")
subprocess.run(cmd, cwd=ROOT)
for f in sorted(OUT.glob("*/prediction.txt")):
    print(f"--- {f.parent.name}\n{f.read_text(encoding='utf-8')}", end="")

if (ROOT / "anchor.jpg").exists() and (ROOT / "anchor_images").exists():
    print("\n=== Unseen-bird test ===")
    subprocess.run([PY, "scripts/test_unseen_birds.py", "anchor.jpg", "anchor_images"], cwd=ROOT)

if OUT.exists():
    os.startfile(OUT)
input("\nPress Enter to close...")
