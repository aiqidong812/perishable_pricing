"""Validation-only selection of LL bandwidth; writes frozen_config.json.

Reads B train/val only. Does not build or touch B test rows.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src3.data import B_CSV, LABEL, NUM, fit_encoder, load, splits, transform
from src3.kernel import KernelNW, LocalLinear

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments3" / "results"
OUT.mkdir(exist_ok=True)
H_GRID = [0.8, 1.0, 1.2, 1.5]
THRESHOLDS = {
    "four_fold_rel_reduction_min": 0.08,
    "bootstrap_ci_upper_max": 0.0,
    "four_fold_abs_bias_max": 3.3,
    "five_six_mae_increase_max": 0.10,
    "interior_mae_increase_max": 0.03,
    "overall_mae_increase_max": 0.02,
    "h_perturb_four_fold_change_max": 0.05,
    "sku_direction_min": 6,
    "sku_worsen_max": 0.2,
    "perm_p_max": 0.05,
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(df, pred):
    err = np.abs(pred - df[LABEL].values)
    a = df["discount_rate"].values
    out = {"overall": float(err.mean()), "n": int(len(df))}
    for name, m in [("a04", a == 0.4), ("a05", a == 0.5), ("a06", a == 0.6),
                    ("a56", np.isin(a, [0.5, 0.6])), ("boundary", a <= 0.5),
                    ("interior", a >= 0.7)]:
        out[name] = float(err[m].mean()) if m.any() else float("nan")
        out[f"n_{name}"] = int(m.sum())
    out["bias_a04"] = float((pred[a == 0.4] - df.loc[a == 0.4, LABEL].values).mean())
    return out


d = load(B_CSV)
v = d[d.action_valid == 1].copy()
tr, va, _ = splits(v)
ohe, sc = fit_encoder(tr)
Xtr, Xva = transform(tr, ohe, sc), transform(va, ohe, sc)
num_off = Xtr.shape[1] - len(NUM)
cols = (num_off + 1, num_off + 2)

rows = []
nw = KernelNW(h=0.6, cols=cols).fit(Xtr, tr[LABEL].values, tr)
p, dg = nw.predict(Xva, va)
s = summarize(va, p); s.update({"model": "NW", "h": 0.6, "fallback": int(dg["fallback"].sum()),
                                "ess_med": float(np.median(dg["ess"]))})
rows.append(s)

for h in H_GRID:
    ll = LocalLinear(h=h, cols=cols).fit(Xtr, tr[LABEL].values, tr)
    p, dg = ll.predict(Xva, va)
    s = summarize(va, p); s.update({"model": "LL", "h": h, "fallback": int(dg["fallback"].sum()),
                                    "ess_med": float(np.median(dg["ess"]))})
    rows.append(s)

sel = pd.DataFrame(rows)
sel.to_csv(OUT / "selection.csv", index=False, encoding="utf-8-sig")
cand = sel[sel.model == "LL"].sort_values(["boundary", "overall"])
best = cand.iloc[0]
config = {
    "data": {"path": str(B_CSV.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(B_CSV)},
    "split": {"train": int(len(tr)), "val": int(len(va))},
    "features": {"n_features": int(Xtr.shape[1]), "kernel_cols": list(cols)},
    "nw": {"h": 0.6},
    "ll": {"h": float(best.h), "lambda_rel": 1e-3, "ridge_on_slopes_only": True},
    "thresholds": THRESHOLDS,
    "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "code_files_sha256": hashlib.sha256(b"".join((ROOT / "src3" / p.name).read_bytes()
                                                 for p in sorted((ROOT / "src3").glob("*.py")))).hexdigest(),
    "selection_rule": "min validation boundary MAE (a<=0.5); tie -> min overall MAE",
}
(OUT / "frozen_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
print(sel.round(4).to_string(index=False))
print("selected LL h =", best.h, "| boundary =", round(float(best.boundary), 4))
