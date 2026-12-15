"""Metrics, day-cluster bootstrap, SKU leave-one-out and permutation tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments3" / "results"


def group_summary(df, pred, label="demand_realized"):
    y = df[label].values.astype(float)
    p = np.clip(np.asarray(pred, float), 0, None)
    e = np.abs(p - y)
    a = df["discount_rate"].values
    out = {
        "n": int(len(df)),
        "overall_MAE": float(e.mean()),
        "overall_RMSE": float(np.sqrt(np.mean((p - y) ** 2))),
        "overall_WAPE": float(e.sum() / max(np.abs(y).sum(), 1e-9)),
        "a04_MAE": float(e[a == 0.4].mean()),
        "a05_MAE": float(e[a == 0.5].mean()),
        "a06_MAE": float(e[a == 0.6].mean()),
        "a56_MAE": float(e[np.isin(a, [0.5, 0.6])].mean()),
        "boundary_MAE": float(e[a <= 0.5].mean()),
        "interior_MAE": float(e[a >= 0.7].mean()),
        "a04_bias": float((p[a == 0.4] - y[a == 0.4]).mean()),
        "n_a04": int((a == 0.4).sum()),
        "n_a05": int((a == 0.5).sum()),
        "n_a06": int((a == 0.6).sum()),
        "n_boundary": int((a <= 0.5).sum()),
        "n_interior": int((a >= 0.7).sum()),
    }
    return out


def bootstrap_pooled_day(df, pred_ll, pred_nw, subset="a04", n_boot=2000, seed=20250601, out_dir=None):
    """Resample days with replacement, pool rows, compute row-level MAE difference.

    This matches the protocol: do NOT average daily MAEs.
    """
    a = df["discount_rate"].values
    mask = (a == 0.4) if subset == "a04" else (a <= 0.5)
    sub = df.loc[mask].copy()
    sub["_ll"] = np.asarray(pred_ll, float)[mask]
    sub["_nw"] = np.asarray(pred_nw, float)[mask]
    sub["_y"] = df.loc[mask, "demand_realized"].values
    sub["_e_ll"] = np.abs(sub["_ll"] - sub["_y"])
    sub["_e_nw"] = np.abs(sub["_nw"] - sub["_y"])

    dates = sub["date"].unique()
    idx_by_day = {d: np.where(sub["date"].values == d)[0] for d in dates}
    n_days = len(dates)
    if n_days == 0:
        return {"error": "no rows in subset"}
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir) if out_dir is not None else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    reps = []
    for _ in range(n_boot):
        draw = rng.choice(n_days, n_days, replace=True)
        idx = np.concatenate([idx_by_day[dates[i]] for i in draw])
        mae_ll = float(sub["_e_ll"].values[idx].mean())
        mae_nw = float(sub["_e_nw"].values[idx].mean())
        reps.append({"mae_ll": mae_ll, "mae_nw": mae_nw, "delta": mae_ll - mae_nw,
                     "n_rows": int(len(idx)), "n_unique_days": int(len(set(draw)))})
    rep = pd.DataFrame(reps)
    rep.to_csv(out_dir / f"bootstrap_{subset}_replicates.csv", index=False, encoding="utf-8-sig")
    obs = {"mae_ll": float(sub["_e_ll"].mean()), "mae_nw": float(sub["_e_nw"].mean()),
           "delta": float(sub["_e_ll"].mean() - sub["_e_nw"].mean()),
           "n_rows": int(len(sub)), "n_days": int(n_days),
           "rows_per_day": {str(d): int((sub["date"] == d).sum()) for d in dates}}
    res = {"observed": obs,
           "ci95": [float(rep.delta.quantile(0.025)), float(rep.delta.quantile(0.975))],
           # Fraction of bootstrap replicates with delta >= 0. It is NOT the
           # tail probability of a null hypothesis test at the observed value.
           "p_one_sided": float((rep.delta >= 0).mean()),
           "p_one_sided_definition": "Pr_boot(delta >= 0); not a classical p-value",
           "n_boot": int(n_boot),
           "n_rows_per_replicate": [int(rep.n_rows.min()), int(rep.n_rows.max())]}
    (out_dir / f"bootstrap_{subset}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def sku_leave_one_out(df, pred_ll, pred_nw):
    a = df["discount_rate"].values
    rows = []
    for sku, g in df.groupby("sku_id"):
        idx = (a == 0.4) & (df["sku_id"].values == sku)
        keep = (a == 0.4) & (df["sku_id"].values != sku)
        if idx.sum() == 0:
            continue
        rows.append({"sku": sku, "n_a04": int(idx.sum()),
                     "delta_all_other": float(np.abs(np.asarray(pred_ll)[keep] - df["demand_realized"].values[keep]).mean()
                                              - np.abs(np.asarray(pred_nw)[keep] - df["demand_realized"].values[keep]).mean()),
                     "delta_own": float(np.abs(np.asarray(pred_ll)[idx] - df["demand_realized"].values[idx]).mean()
                                        - np.abs(np.asarray(pred_nw)[idx] - df["demand_realized"].values[idx]).mean())})
    return pd.DataFrame(rows)
