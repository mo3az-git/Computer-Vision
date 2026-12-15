"""Press Run: tests test_images, then the anchor test. Put this file in the project root."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv" / "Scripts" / "python.exe"
PY = str(VENV) if VENV.exists() else sys.executable   # own venv if present, else the current Python
OUT = ROOT / "outputs"

# remove results of the previous run
for pattern in ("*.txt", "*_mask.png", "*_detection.png"):
    for f in OUT.glob(pattern):
        f.unlink()

print("=== Test pipeline ===")
subprocess.run([PY, "src/test_pipeline.py", "test_images", "outputs"], cwd=ROOT)
for f in sorted(OUT.glob("*.txt")):
    print(f"--- {f.stem}\n{f.read_text(encoding='utf-8')}", end="")

if (ROOT / "anchor.jpg").exists() and (ROOT / "anchor_images").exists():
    print("\n=== Anchor test ===")
    subprocess.run([PY, "src/anchor_test.py", "anchor.jpg", "anchor_images"], cwd=ROOT)

if OUT.exists():
    os.startfile(OUT)
input("\nPress Enter to close...")
