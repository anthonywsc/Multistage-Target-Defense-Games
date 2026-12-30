"""Run the manuscript numerical checks and regenerate numerical figures."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
for folder in ("qa", "figures", "tmp", "results"):
    (ROOT / folder).mkdir(exist_ok=True)
steps = [
    "scripts/experiments.py",
    "research/independent_recheck_20261127.py",
    "scripts/verify_margin_trajectories.py",
    "scripts/figures.py",
]
for step in steps:
    print("Running " + step, flush=True)
    subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT, check=True)
print("Reproduction completed. See qa/ and figures/.")
