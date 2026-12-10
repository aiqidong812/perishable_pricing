"""One worked example with genuine decision divergence (same 26-dim KNN config as main table)."""
from __future__ import annotations

import json

import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import LABEL, NUM, ROOT, build_matrices, fit_encoder, load_valid_decisions, split_frames
from models import GlobalGBM

OUT = ROOT / "experiments2"
MARGIN = 0.15
DISCOUNTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

d = load_valid_decisions()
tr, va, te = split_frames(d)
Xtr, Xva, Xte, names = build_matrices(tr, va, te)
num_off = len(names) - len(NUM)
ohe, sc = fit_encoder(tr)
mu_d, sd_d = float(sc.mean_[1]), float(sc.scale_[1])

gbm = GlobalGBM(n_estimators=400, learning_rate=0.05, num_leaves=31).fit(Xtr, tr[LABEL].values)

CAT2 = ["store_id", "sku_id", "slot_key", "weekday_key", "weather"]
NUM2 = ["list_price", "discount_rate", "inventory_start"]
ohe2 = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[CAT2])
sc2 = StandardScaler().fit(tr[NUM2].astype(float))


def x2(df):
    return np.hstack([ohe2.transform(df[CAT2]), sc2.transform(df[NUM2].astype(float))])


knn = KNeighborsRegressor(n_neighbors=50, weights="uniform", n_jobs=-1).fit(x2(tr), tr[LABEL].values)

# Search for a clear morning/midday divergence case on a high-volume SKU (BAG) where KNN holds 1.0 and GBM discounts
chosen = None
for _, row in te[(te.sku_id == "BAG") & (te.slot_id.isin([2, 3, 4])) & (te.store_id == "S1")].iterrows():
    idx = te.index.get_loc(row.name)
    cands = [a for a in DISCOUNTS if round(row.list_price * a, 1) >= row.unit_cost * (1 + MARGIN)] or [1.0]
    out = []
    for a in DISCOUNTS:
        Z = Xte[idx].reshape(1, -1).copy()
        Z[0, num_off + 1] = (a - mu_d) / sd_d
        dfc = row.to_frame().T.copy()
        dfc["discount_rate"] = a
        pg = float(gbm.predict(Z)[0])
        pk = float(knn.predict(x2(dfc))[0])
        price = round(row.list_price * a, 1)
        out.append({
            "discount": a,
            "gbm": round(pg, 2),
            "knn": round(pk, 2),
            "profit_gbm": round(min(pg, row.inventory_start) * (price - row.unit_cost), 2),
            "profit_knn": round(min(pk, row.inventory_start) * (price - row.unit_cost), 2),
        })
    best_g = max([c for c in out if c["discount"] in cands], key=lambda c: c["profit_gbm"])["discount"]
    best_k = max([c for c in out if c["discount"] in cands], key=lambda c: c["profit_knn"])["discount"]
    if best_k == 1.0 and best_g <= 0.7:
        chosen = (row, out, best_g, best_k)
        break

# Fallback if no BAG slot 2-4 record matches <=0.7: allow any BAG record where best_k == 1.0 and best_g < 1.0
if chosen is None:
    for _, row in te[(te.sku_id == "BAG") & (te.store_id == "S1")].iterrows():
        idx = te.index.get_loc(row.name)
        cands = [a for a in DISCOUNTS if round(row.list_price * a, 1) >= row.unit_cost * (1 + MARGIN)] or [1.0]
        out = []
        for a in DISCOUNTS:
            Z = Xte[idx].reshape(1, -1).copy()
            Z[0, num_off + 1] = (a - mu_d) / sd_d
            dfc = row.to_frame().T.copy()
            dfc["discount_rate"] = a
            pg = float(gbm.predict(Z)[0])
            pk = float(knn.predict(x2(dfc))[0])
            price = round(row.list_price * a, 1)
            out.append({
                "discount": a,
                "gbm": round(pg, 2),
                "knn": round(pk, 2),
                "profit_gbm": round(min(pg, row.inventory_start) * (price - row.unit_cost), 2),
                "profit_knn": round(min(pk, row.inventory_start) * (price - row.unit_cost), 2),
            })
        best_g = max([c for c in out if c["discount"] in cands], key=lambda c: c["profit_gbm"])["discount"]
        best_k = max([c for c in out if c["discount"] in cands], key=lambda c: c["profit_knn"])["discount"]
        if best_k == 1.0 and best_g <= 0.8:
            chosen = (row, out, best_g, best_k)
            break

row, out, best_g, best_k = chosen
res = {
    "date": str(row.date), "store": row.store_id, "sku": row.sku_id, "slot": int(row.slot_id),
    "inventory": int(row.inventory_start), "cost": float(row.unit_cost), "list_price": float(row.list_price),
    "best_discount_gbm": best_g, "best_discount_knn": best_k,
    "model_note": "KNN = 26-dim, k=50 (same as main table)", "candidates": out,
}
json.dump(res, open(OUT / "mechanism_example.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
