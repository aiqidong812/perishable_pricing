"""Stage-2 pilot 4: shape-constrained (monotone) kernel smoothing.

Base: fixed NW h=0.6 in sku x slot blocks on (discount, inventory), as assignment 2.
Variant: for each decision state, predict demand at all seven discount levels with the
same inventory, then project onto the decreasing sequence by isotonic regression
(PAVA), and read off the prediction at the observed discount. This uses the law of
demand as shape information without borrowing across price levels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
OUT = ROOT / "experiments3" / "results"
DIS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

df = pd.read_csv(CSV, encoding="utf-8-sig")
valid = df[df.action_valid == 1].copy()
tr = valid[valid.split == "train"].copy()
te = valid[valid.split == "test"].copy()
NUM2 = ["discount_rate", "inventory_start"]
mu, sd = tr[NUM2].mean(), tr[NUM2].std(ddof=0)
z_disc = lambda a: (a - mu["discount_rate"]) / sd["discount_rate"]
tr["block"] = tr["sku_id"] + "|" + tr["slot_id"].astype(str)
te["block"] = te["sku_id"] + "|" + te["slot_id"].astype(str)
blocks = {b: (np.column_stack([(g.discount_rate - mu.discount_rate) / sd.discount_rate,
                               (g.inventory_start - mu.inventory_start) / sd.inventory_start]),
              g.demand_realized.values.astype(float), float(g.demand_realized.mean()))
          for b, g in tr.groupby("block")}
gmean = float(tr.demand_realized.mean())


def pava_decreasing(y):
    # pool adjacent violators for non-increasing fit
    y = list(map(float, y))
    blocks_ = [[v, 1] for v in y]
    i = 0
    while i < len(blocks_) - 1:
        if blocks_[i][0] < blocks_[i + 1][0]:
            v = (blocks_[i][0] * blocks_[i][1] + blocks_[i + 1][0] * blocks_[i + 1][1]) / (blocks_[i][1] + blocks_[i + 1][1])
            blocks_[i:i + 2] = [[v, blocks_[i][1] + blocks_[i + 1][1]]]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = []
    for v, n in blocks_:
        out.extend([v] * n)
    return np.array(out)


def predict_row(row, monotone):
    b = row.block
    if b not in blocks:
        return np.repeat(gmean, len(DIS)), np.repeat(gmean, len(DIS))
    z, y, bmean = blocks[b]
    zi = (row.inventory_start - mu["inventory_start"]) / sd["inventory_start"]
    raw = []
    for a in DIS:
        d2 = (z[:, 0] - z_disc(a)) ** 2 + (z[:, 1] - zi) ** 2
        w = np.exp(-d2 / (2 * 0.36))
        s = w.sum()
        raw.append(bmean if s < 1e-8 else float(np.dot(w, y) / s))
    raw = np.clip(np.array(raw), 0, None)
    fit = pava_decreasing(raw) if monotone else raw
    return raw, fit


rows = []
for row in te.itertuples():
    raw, fit = predict_row(row, True)
    rows.append((row.discount_rate, row.demand_realized, raw[DIS.index(row.discount_rate)],
                 fit[DIS.index(row.discount_rate)]))
a = pd.DataFrame(rows, columns=["a", "y", "nw", "iso"])
a["disc_group"] = pd.cut(a.a, [0.39, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01],
                         labels=["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
for c in ["nw", "iso"]:
    a[f"e_{c}"] = (a[c] - a.y).abs()
    a[f"bias_{c}"] = a[c] - a.y
summ = a.groupby("disc_group", observed=True).agg(n=("y", "size"), MAE_nw=("e_nw", "mean"),
                                                  MAE_iso=("e_iso", "mean"), bias_nw=("bias_nw", "mean"),
                                                  bias_iso=("bias_iso", "mean")).round(3)
print(summ.to_string())
print("overall", round(a.e_nw.mean(), 4), round(a.e_iso.mean(), 4))
print("violation share", float((a.nw < 0).mean()))

rng = np.random.default_rng(20240301)
d = pd.Series(a.e_iso - a.e_nw).groupby(te["date"].values).mean()
bs = [float(np.mean(rng.choice(d.values, len(d), replace=True))) for _ in range(2000)]
res = {"MAE_nw": float(a.e_nw.mean()), "MAE_iso": float(a.e_iso.mean()),
       "mean_diff": float(d.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
       "by_discount": summ.reset_index().to_dict("records")}
a.assign(date=te["date"].values, sku=te["sku_id"].values, slot=te["slot_id"].values).to_csv(
    OUT / "isotonic_pilot_predictions.csv", index=False, encoding="utf-8-sig")
with open(OUT / "isotonic_pilot.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
