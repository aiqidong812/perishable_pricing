"""Stage-2 audit: local sample density and effective sample size of fixed-bandwidth NW.

Mirrors src2/models.py KernelNW (block = sku_id x slot_id, Gaussian kernel on
standardized discount_rate and inventory_start, h=0.6) without importing src2.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
OUT = ROOT / "experiments3" / "results"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(CSV, encoding="utf-8-sig")
valid = df[df.action_valid == 1].copy()
tr = valid[valid.split == "train"].copy()
va = valid[valid.split == "val"].copy()
te = valid[valid.split == "test"].copy()

NUM2 = ["discount_rate", "inventory_start"]
mu = tr[NUM2].mean()
sd = tr[NUM2].std(ddof=0)
for d in (tr, va, te):
    d["z_disc"] = (d["discount_rate"] - mu["discount_rate"]) / sd["discount_rate"]
    d["z_inv"] = (d["inventory_start"] - mu["inventory_start"]) / sd["inventory_start"]

tr["block"] = tr["sku_id"] + "|" + tr["slot_id"].astype(str)
te["block"] = te["sku_id"] + "|" + te["slot_id"].astype(str)
blocks = {b: g for b, g in tr.groupby("block")}


def nw_predict(row, h):
    g = blocks.get(row.block)
    if g is None:
        return float(tr["demand_realized"].mean()), 0.0, 0.0, 0, 0.0
    d2 = (g["z_disc"].values - row.z_disc) ** 2 + (g["z_inv"].values - row.z_inv) ** 2
    w = np.exp(-d2 / (2 * h * h))
    s = w.sum()
    if s < 1e-8:
        return float(g["demand_realized"].mean()), 0.0, 0.0, len(g), 0.0
    ess = s * s / np.sum(w * w)
    yhat = float(np.dot(w, g["demand_realized"].values) / s)
    return yhat, ess, float(w.max() / s), len(g), float(np.sqrt(d2.min()))


rows = []
for h in [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]:
    preds = []
    for row in te.itertuples():
        yhat, ess, wmax, nb, dmin = nw_predict(row, h)
        preds.append((yhat, ess, wmax, nb, dmin))
    a = np.array(preds)
    te[f"pred_{h}"] = np.clip(a[:, 0], 0, None)
    if h == 0.6:
        te["ess"] = a[:, 1]
        te["wmax"] = a[:, 2]
        te["n_block"] = a[:, 3]
        te["dmin"] = a[:, 4]
    rows.append({"h": h, "MAE": float(np.mean(np.abs(te[f"pred_{h}"] - te["demand_realized"]))),
                 "ESS_median": float(np.median(a[:, 1])), "ESS_p10": float(np.quantile(a[:, 1], 0.1)),
                 "wmax_median": float(np.median(a[:, 2]))})

pd.DataFrame(rows).to_csv(OUT / "bandwidth_grid.csv", index=False, encoding="utf-8-sig")

te["abs_err"] = (te["pred_0.6"] - te["demand_realized"]).abs()
te["disc_group"] = pd.cut(te["discount_rate"], [0.39, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01],
                          labels=["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
q = pd.qcut(te["ess"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
te["ess_q"] = q

summary = {
    "rows_total": int(len(df)),
    "rows_valid": int(len(valid)),
    "train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
    "discount_counts_train": tr["discount_rate"].value_counts().sort_index().to_dict(),
    "discount_counts_test": te["discount_rate"].value_counts().sort_index().to_dict(),
    "discount_share_valid": (valid["discount_rate"].value_counts(normalize=True).sort_index().round(4)).to_dict(),
    "ess_by_discount": te.groupby("disc_group", observed=True)["ess"].agg(["count", "median", "mean", "min"]).round(3).to_dict(),
    "err_by_discount": te.groupby("disc_group", observed=True)["abs_err"].agg(["count", "mean", "median"]).round(3).to_dict(),
    "err_by_ess_quartile": te.groupby("ess_q", observed=True)["abs_err"].agg(["count", "mean", "median"]).round(3).to_dict(),
    "ess_overall": te["ess"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict(),
    "wmax_overall": te["wmax"].describe(percentiles=[0.5, 0.9, 0.99]).round(4).to_dict(),
    "corr_ess_abserr_spearman": float(te["ess"].corr(te["abs_err"], method="spearman")),
    "n_test_ess_lt5": int((te["ess"] < 5).sum()),
    "n_test_ess_lt10": int((te["ess"] < 10).sum()),
}

# sparsity of training support by block x discount
sup = (tr.groupby(["sku_id", "slot_id", "discount_rate"]).size()
       .rename("n").reset_index())
summary["blocks_total"] = int(len(sup))
summary["blocks_n_lt5"] = int((sup["n"] < 5).sum())
summary["blocks_n_lt10"] = int((sup["n"] < 10).sum())
summary["deep_blocks"] = sup[sup.discount_rate <= 0.5].sort_values("n").head(20).to_dict("records")
summary["deep_block_count_dist"] = sup[sup.discount_rate <= 0.5]["n"].value_counts().sort_index().to_dict()

pd.DataFrame(sup).to_csv(OUT / "block_support.csv", index=False, encoding="utf-8-sig")
te[["date", "store_id", "sku_id", "slot_id", "discount_rate", "inventory_start",
    "demand_realized", "pred_0.6", "abs_err", "ess", "wmax", "n_block", "dmin", "ess_q"]].to_csv(
    OUT / "test_ess.csv", index=False, encoding="utf-8-sig")

with open(OUT / "audit_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

print(json.dumps(summary, ensure_ascii=False, indent=2, default=str)[:6000])
print("\nbandwidth grid\n", pd.DataFrame(rows).round(3).to_string(index=False))
print("\nerr by discount\n", te.groupby("disc_group", observed=True)["abs_err"].agg(["count", "mean"]).round(3).to_string())
print("\nerr by ess quartile\n", te.groupby("ess_q", observed=True)["abs_err"].agg(["count", "mean"]).round(3).to_string())
