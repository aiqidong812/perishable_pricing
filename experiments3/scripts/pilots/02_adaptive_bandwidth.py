"""Stage-2 pilot: does a density-adaptive bandwidth help where fixed NW is weak?

This is a diagnostic pilot, not the final model. Three rules are compared:
  fixed      : h = 0.6 everywhere (assignment-2 choice)
  floor_k    : h(x) = max(0.6, d_k(x))  (only expand sparse points)
  clip_k     : h(x) = clip(d_k(x), 0.4, 1.5)
d_k is the distance to the k-th nearest training point in the same sku x slot block,
in the same two standardized dimensions used by src2/models.py KernelNW.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
OUT = ROOT / "experiments3" / "results"
OUT.mkdir(exist_ok=True)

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
    z = np.column_stack([g["z_disc"].values, g["z_inv"].values])
    store[b] = (z, g["demand_realized"].values.astype(float), float(g["demand_realized"].mean()))
gmean = float(tr["demand_realized"].mean())


def predict(row, rule, k=50):
    b = row.block
    if b not in store:
        return gmean, 0.0, 0.0
    z, y, bmean = store[b]
    d2 = ((z - np.array([row.z_disc, row.z_inv])) ** 2).sum(axis=1)
    if rule == "fixed":
        h = 0.6
    else:
        kk = min(k, len(d2))
        dk = float(np.sqrt(np.partition(d2, kk - 1)[kk - 1]))
        h = max(0.6, dk) if rule == "floor" else float(np.clip(dk, 0.4, 1.5))
    w = np.exp(-d2 / (2 * h * h))
    s = w.sum()
    if s < 1e-8:
        return bmean, 0.0, 0.0
    return float(np.dot(w, y) / s), float(s * s / np.sum(w * w)), float(w.max() / s)


configs = [("fixed", 50)] + [(r, k) for r in ("floor", "clip") for k in (20, 50, 100)]
res, preds = [], {}
te["disc_group"] = pd.cut(te["discount_rate"], [0.39, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01],
                          labels=["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
for rule, k in configs:
    name = rule if rule == "fixed" else f"{rule}{k}"
    out = [predict(row, rule, k) for row in te.itertuples()]
    a = np.array(out)
    pred = np.clip(a[:, 0], 0, None)
    preds[name] = pred
    te["_e"] = np.abs(pred - te["demand_realized"].values)
    te["_ess"] = a[:, 1]
    by = te.groupby("disc_group", observed=True)["_e"].mean()
    res.append({
        "config": name,
        "MAE": float(te["_e"].mean()),
        "MAE_0.4": float(by.get("0.4", np.nan)),
        "MAE_05_06": float(te[te.disc_group.isin(["0.5", "0.6"])]["_e"].mean()),
        "MAE_09_10": float(te[te.disc_group.isin(["0.9", "1.0"])]["_e"].mean()),
        "ESS_median": float(np.median(a[:, 1])),
        "ESS_p10": float(np.quantile(a[:, 1], 0.1)),
        "wmax_p99": float(np.quantile(a[:, 2], 0.99)),
    })

out = pd.DataFrame(res)
out.to_csv(OUT / "adaptive_pilot.csv", index=False, encoding="utf-8-sig")
te[["date", "store_id", "sku_id", "slot_id", "discount_rate", "demand_realized",
    "disc_group"]].assign(**{f"pred_{k}": v for k, v in preds.items()}).to_csv(
    OUT / "adaptive_pilot_predictions.csv", index=False, encoding="utf-8-sig")
print(out.round(3).to_string(index=False))

# day-block bootstrap of the best-looking contrast vs fixed
rng = np.random.default_rng(20240301)
dates = te["date"].unique()
diffs = {}
for name in preds:
    if name == "fixed":
        continue
    err_new = np.abs(preds[name] - te["demand_realized"].values)
    err_fix = np.abs(preds["fixed"] - te["demand_realized"].values)
    d = pd.Series(err_new - err_fix).groupby(te["date"].values).mean()
    bs = [float(np.mean(rng.choice(d.values, len(d), replace=True))) for _ in range(2000)]
    diffs[name] = {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
with open(OUT / "adaptive_pilot_bootstrap.json", "w", encoding="utf-8") as f:
    json.dump(diffs, f, ensure_ascii=False, indent=2)
print(json.dumps(diffs, ensure_ascii=False, indent=2))
