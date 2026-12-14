"""Stage-2 pilot 2: local-linear kernel vs NW at the deep-discount boundary."""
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
NUM2 = ["discount_rate", "inventory_start"]
mu, sd = tr[NUM2].mean(), tr[NUM2].std(ddof=0)
for d in (tr, te):
    d["z_disc"] = (d["discount_rate"] - mu["discount_rate"]) / sd["discount_rate"]
    d["z_inv"] = (d["inventory_start"] - mu["inventory_start"]) / sd["inventory_start"]
tr["block"] = tr["sku_id"] + "|" + tr["slot_id"].astype(str)
te["block"] = te["sku_id"] + "|" + te["slot_id"].astype(str)

store = {}
for b, g in tr.groupby("block"):
    store[b] = (np.column_stack([g["z_disc"].values, g["z_inv"].values]),
                g["demand_realized"].values.astype(float), float(g["demand_realized"].mean()))
gmean = float(tr["demand_realized"].mean())


def nw(z, y, x, h):
    d2 = ((z - x) ** 2).sum(axis=1)
    w = np.exp(-d2 / (2 * h * h))
    s = w.sum()
    if s < 1e-8:
        return None
    return float(np.dot(w, y) / s)


def local_linear(z, y, x, h, ridge=1e-3):
    d2 = ((z - x) ** 2).sum(axis=1)
    w = np.exp(-d2 / (2 * h * h))
    s = w.sum()
    if s < 1e-8:
        return None
    dz = z - x
    X = np.column_stack([np.ones(len(z)), dz[:, 0], dz[:, 1]])
    XtW = X.T * w
    A = XtW @ X
    A[1:, 1:] += ridge * np.trace(A[1:, 1:]) / 2 * np.eye(2)
    try:
        beta = np.linalg.solve(A, XtW @ y)
    except np.linalg.LinAlgError:
        return None
    return float(beta[0])


def run(kind, h, ridge=1e-3):
    out, ess = [], []
    for row in te.itertuples():
        x = np.array([row.z_disc, row.z_inv])
        if row.block not in store:
            out.append(gmean); ess.append(0.0); continue
        z, y, bmean = store[row.block]
        d2 = ((z - x) ** 2).sum(axis=1)
        w = np.exp(-d2 / (2 * h * h))
        s = w.sum()
        if s < 1e-8:
            out.append(bmean); ess.append(0.0); continue
        ess.append(float(s * s / np.sum(w * w)))
        if kind == "nw":
            out.append(float(np.dot(w, y) / s))
        else:
            val = local_linear(z, y, x, h, ridge)
            out.append(bmean if val is None else val)
    return np.clip(np.array(out), 0, None), np.array(ess)


configs = [("nw", 0.6), ("ll", 0.4), ("ll", 0.5), ("ll", 0.6), ("ll", 0.8), ("ll", 1.0), ("ll", 1.2), ("ll", 1.5)]
te["disc_group"] = pd.cut(te["discount_rate"], [0.39, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01],
                          labels=["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
rows, preds = [], {}
for kind, h in configs:
    pred, ess = run(kind, h)
    name = f"{kind}{h}"
    preds[name] = pred
    e = np.abs(pred - te["demand_realized"].values)
    by = pd.Series(e).groupby(te["disc_group"].values, observed=True).mean()
    rows.append({"config": name, "MAE": float(e.mean()), "MAE_0.4": float(by.get("0.4", np.nan)),
                 "MAE_05_06": float(np.mean(e[te.disc_group.isin(["0.5", "0.6"])])),
                 "MAE_09_10": float(np.mean(e[te.disc_group.isin(["0.9", "1.0"])])),
                 "ESS_median": float(np.median(ess))})
    te[name] = pred
out = pd.DataFrame(rows)
out.to_csv(OUT / "local_linear_pilot.csv", index=False, encoding="utf-8-sig")
print(out.round(3).to_string(index=False))

rng = np.random.default_rng(20240301)
base = np.abs(preds["nw0.6"] - te["demand_realized"].values)
diffs = {}
for name, pred in preds.items():
    if name == "nw0.6":
        continue
    d = pd.Series(np.abs(pred - te["demand_realized"].values) - base).groupby(te["date"].values).mean()
    bs = [float(np.mean(rng.choice(d.values, len(d), replace=True))) for _ in range(2000)]
    diffs[name] = {"mean_diff": float(d.mean()),
                   "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
with open(OUT / "local_linear_bootstrap.json", "w", encoding="utf-8") as f:
    json.dump(diffs, f, ensure_ascii=False, indent=2)
print(json.dumps(diffs, ensure_ascii=False, indent=2))
