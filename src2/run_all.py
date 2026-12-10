"""Run the full assignment-2 pipeline from any working directory."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["run_experiments.py", "pricing.py", "example.py", "figures.py", "make_table.py"]

for step in STEPS:
    print(f"\n=== {step} ===", flush=True)
    r = subprocess.run([sys.executable, str(HERE / step)], cwd=str(HERE))
    if r.returncode != 0:
        raise SystemExit(f"{step} failed with code {r.returncode}")
print("\nAll steps finished.")
