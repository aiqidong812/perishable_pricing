"""Attribution supplement: same-bandwidth NW vs LL on A (provided) and B (confirmation).

Exploratory by design: reads the frozen feature/split definitions, but does not
touch frozen_config.json, decision.json or any frozen result file. Its purpose is
to separate the local-linear term from bandwidth selection, and to compare the
same variant across two seeds of the same generator.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src3.data import A_CSV, B_CSV, LABEL, NUM, build_matrices, load, splits
from src3.evaluate import group_summary
from src3.kernel import KernelNW, LocalLinear

H_GRID = (0.6, 0.96, 1.2, 1.44)
rows = []
for tag, csv in (("A", A_CSV), ("B", B_CSV)):
    d = load(csv)
    v = d[d.action_valid == 1].copy()
    tr, va, te = splits(v)
    Xtr, Xva, Xte, names = build_matrices(tr, va, te)
    num_off = Xtr.shape[1] - len(NUM)
    cols = (num_off + 1, num_off + 2)
    for h in H_GRID:
        for cls, name in ((KernelNW, "NW"), (LocalLinear, "LL")):
            p = cls(h, cols).fit(Xtr, tr[LABEL].values, tr).predict(Xte, te, return_diag=False)
            s = group_summary(te, p)
            rows.append({"data": tag, "h": h, "model": name,
                         "n": s["n"], "n_a04": s["n_a04"],
                         "overall_MAE": s["overall_MAE"], "a04_MAE": s["a04_MAE"],
                         "a56_MAE": s["a56_MAE"], "boundary_MAE": s["boundary_MAE"],
                         "interior_MAE": s["interior_MAE"], "a04_bias": s["a04_bias"]})
out = ROOT / "experiments3" / "results" / "same_bandwidth_ab.csv"
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
df = pd.DataFrame(rows)
piv = df.pivot_table(index=["data", "h"], columns="model",
                     values=["overall_MAE", "a04_MAE", "boundary_MAE"])
piv[("delta", "a04")] = piv[("a04_MAE", "LL")] - piv[("a04_MAE", "NW")]
piv[("delta", "overall")] = piv[("overall_MAE", "LL")] - piv[("overall_MAE", "NW")]
print(piv.round(4).to_string())
print("written:", out)
