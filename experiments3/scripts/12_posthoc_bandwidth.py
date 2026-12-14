"""Exploratory post-hoc bandwidth grid on B test (not part of the frozen decision)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src3.data import B_CSV, LABEL, NUM, build_matrices, load, splits
from src3.evaluate import group_summary
from src3.kernel import KernelNW, LocalLinear


d = load(B_CSV)
v = d[d.action_valid == 1]
tr, va, te = splits(v)
Xtr, Xva, Xte, names = build_matrices(tr, va, te)
num_off = Xtr.shape[1] - len(NUM)
cols = (num_off + 1, num_off + 2)
rows = []
for h in (0.6, 0.8, 0.96, 1.0, 1.2, 1.44, 1.5):
    p = KernelNW(h, cols).fit(Xtr, tr[LABEL].values, tr).predict(Xte, te, return_diag=False)
    s = group_summary(te, p); s.update({"model": "NW_posthoc", "h": h}); rows.append(s)
for h in (0.96, 1.2, 1.44):
    p = LocalLinear(h, cols).fit(Xtr, tr[LABEL].values, tr).predict(Xte, te, return_diag=False)
    s = group_summary(te, p); s.update({"model": "LL_posthoc", "h": h}); rows.append(s)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "experiments3" / "results" / "posthoc_bandwidth.csv", index=False, encoding="utf-8-sig")
print(df[["model", "h", "overall_MAE", "a04_MAE", "boundary_MAE", "a04_bias", "interior_MAE"]].round(4).to_string(index=False))
