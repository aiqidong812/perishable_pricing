"""Stage-2 pilot 6: local quadratic kernel at the deep-discount boundary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
OUT = ROOT / "experiments3" / "results"

df = pd.read_csv(CSV, encoding="utf-8-sig")
valid = df[df.action_valid == 1].copy()
tr = valid[valid.split == "train"].copy()
te = valid[valid.split == "test"].copy()
mu, sd = tr[["discount_rate", "inventory_start"]].mean(), tr[["discount_rate", "inventory_start"]].std(ddof=0)
for d in (tr, te):
    d["z_disc"] = (d.discount_rate - mu.discount_rate) / sd.discount_rate
    d["z_inv"] = (d.inventory_start - mu.inventory_start) / sd.inventory_start
tr["block"] = tr.sku_id + "|" + tr.slot_id.astype(str)
te["block"] = te.sku_id + "|" + te.slot_id.astype(str)
store = {b: (g[["z_disc", "z_inv"]].values, g.demand_realized.values.astype(float), float(g.demand_realized.mean()))
         for b, g in tr.groupby("block")}
gmean = float(tr.demand_realized.mean())


def fit_predict(z, y, x, h, degree, ridge=1e-3):
    d2 = ((z - x) ** 2).sum(axis=1)
    w = np.exp(-d2 / (2 * h * h))
    s = w.sum()
    if s < 1e-8:
        return None
    dz, di = z[:, 0] - x[0], z[:, 1] - x[1]
    cols = [np.ones(len(z)), dz, di]
    if degree == 2:
        cols += [dz * dz, dz * di, di * di]
    X = np.column_stack(cols)
    XtW = X.T * w
    A = XtW @ X
    p = A.shape[0]
    A[1:, 1:] += ridge * np.trace(A[1:, 1:]) / (p - 1) * np.eye(p - 1)
    try:
        beta = np.linalg.solve(A, XtW @ y)
    except np.linalg.LinAlgError:
        return None
    return float(beta[0])


def run(degree, h):
    pred, ess = [], []
    for row in te.itertuples():
        x = np.array([row.z_disc, row.z_inv])
        if row.block not in store:
            pred.append(gmean); ess.append(0.0); continue
        z, y, bmean = store[row.block]
        d2 = ((z - x) ** 2).sum(axis=1)
        w = np.exp(-d2 / (2 * h * h)); s = w.sum()
        ess.append(float(s * s / np.sum(w * w)) if s > 1e-8 else 0.0)
        val = fit_predict(z, y, x, h, degree)
        pred.append(bmean if val is None else val)
    return np.clip(np.array(pred), 0, None), np.array(ess)


te["disc_group"] = pd.cut(te.discount_rate, [0.39, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01],
                          labels=["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
rows, preds = [], {}
for degree, h in [(1, 1.2), (2, 0.8), (2, 1.0), (2, 1.2), (2, 1.5)]:
    p, e = run(degree, h)
    name = f"l{degree}_{h}"
    preds[name] = p
    err = np.abs(p - te.demand_realized.values)
    by = pd.Series(err).groupby(te.disc_group.values, observed=True).mean()
    rows.append({"config": name, "MAE": float(err.mean()), "MAE_0.4": float(by.get("0.4", np.nan)),
                 "MAE_05_06": float(err[te.disc_group.isin(["0.5", "0.6"])].mean()),
                 "MAE_09_10": float(err[te.disc_group.isin(["0.9", "1.0"])].mean())})
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(OUT / "local_quadratic_pilot.csv", index=False, encoding="utf-8-sig")
