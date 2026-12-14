"""Stage-2 pilot 5: kernel-weighted partially linear model with block intercepts.

y_ij = alpha_b + beta' (x_ij - xbar_b) + eps, with kernel weights around the target.
Block intercepts absorb sku x slot levels; the price/inventory slope is pooled across
blocks, so deep-discount states can borrow slope information without borrowing levels.
"""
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

bm = tr.groupby("block")[["demand_realized", "z_disc", "z_inv"]].mean()
tr = tr.join(bm, on="block", rsuffix="_b")
tr["ry"] = tr.demand_realized - tr.demand_realized_b
tr["rd"] = tr.z_disc - tr.z_disc_b
tr["ri"] = tr.z_inv - tr.z_inv_b
Z = tr[["z_disc", "z_inv"]].values
RY = tr.ry.values
RD = tr[["rd", "ri"]].values
gmean = float(tr.demand_realized.mean())
bars = bm.to_dict("index")


def run(h, ridge=1e-6):
    pred, ess = [], []
    for row in te.itertuples():
        x = np.array([row.z_disc, row.z_inv])
        d2 = ((Z - x) ** 2).sum(axis=1)
        w = np.exp(-d2 / (2 * h * h))
        s = w.sum()
        if s < 1e-8:
            pred.append(gmean); ess.append(0.0); continue
        # weighted regression of residual y on residual z, no intercept
        A = (RD * w[:, None]).T @ RD
        A += ridge * np.trace(A) / 2 * np.eye(2)
        b = (RD * w[:, None]).T @ RY
        try:
            beta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            beta = np.zeros(2)
        bar = bars.get(row.block)
        if bar is None:
            pred.append(gmean)
        else:
            pred.append(bar["demand_realized"] + beta @ (x - np.array([bar["z_disc"], bar["z_inv"]])))
        ess.append(float(s * s / np.sum(w * w)))
    return np.clip(np.array(pred), 0, None), np.array(ess)


te["disc_group"] = pd.cut(te.discount_rate, [0.39, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01],
                          labels=["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
rows, preds = [], {}
for h in [0.6, 1.0, 1.5, 2.0, 3.0]:
    p, e = run(h)
    preds[f"pl{h}"] = p
    err = np.abs(p - te.demand_realized.values)
    by = pd.Series(err).groupby(te.disc_group.values, observed=True).mean()
    rows.append({"config": f"pl{h}", "MAE": float(err.mean()), "MAE_0.4": float(by.get("0.4", np.nan)),
                 "MAE_05_06": float(err[te.disc_group.isin(["0.5", "0.6"])].mean()),
                 "MAE_09_10": float(err[te.disc_group.isin(["0.9", "1.0"])].mean()),
                 "ESS_median": float(np.median(e))})
out = pd.DataFrame(rows)
out.to_csv(OUT / "partially_linear_pilot.csv", index=False, encoding="utf-8-sig")
print(out.round(3).to_string(index=False))

# baseline NW for comparison
store = {b: (g[["z_disc", "z_inv"]].values, g.demand_realized.values.astype(float), float(g.demand_realized.mean()))
         for b, g in tr.groupby("block")}
def nw():
    p, e = [], []
    for row in te.itertuples():
        d = store.get(row.block)
        if d is None:
            p.append(gmean); e.append(0.0); continue
        d2 = ((d[0] - np.array([row.z_disc, row.z_inv])) ** 2).sum(axis=1)
        w = np.exp(-d2 / (2 * 0.36)); s = w.sum()
        p.append(float(np.dot(w, d[1]) / s) if s > 1e-8 else d[2])
        e.append(float(s * s / np.sum(w * w)) if s > 1e-8 else 0.0)
    return np.clip(np.array(p), 0, None)
preds["nw"] = nw()
base = np.abs(preds["nw"] - te.demand_realized.values)
rng = np.random.default_rng(20240301)
diffs = {}
for name, p in preds.items():
    if name == "nw":
        continue
    d = pd.Series(np.abs(p - te.demand_realized.values) - base).groupby(te.date.values).mean()
    bs = [float(np.mean(rng.choice(d.values, len(d), replace=True))) for _ in range(2000)]
    diffs[name] = {"mean_diff": float(d.mean()),
                   "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
with open(OUT / "partially_linear_bootstrap.json", "w", encoding="utf-8") as f:
    json.dump(diffs, f, ensure_ascii=False, indent=2)
print(json.dumps(diffs, ensure_ascii=False, indent=2))
