"""Rebuild bootstrap JSON/CSV deterministically from frozen test predictions.

Used after a unit-test side effect overwrote the 4-fold replicate CSV with a
20-draw test-sized sample. No model refit; predictions are read from disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src3.evaluate import bootstrap_pooled_day

d = pd.read_csv(ROOT / "experiments3" / "results" / "test_predictions.csv", encoding="utf-8-sig")
for subset in ("a04", "boundary"):
    r = bootstrap_pooled_day(d, d.pred_ll.values, d.pred_nw.values, subset, n_boot=2000, seed=20250601)
    print(subset, r["observed"]["delta"], r["ci95"], r["p_one_sided"], r["n_boot"])
