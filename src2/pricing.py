"""Pricing replay with state-consistent features, full seven slots, common random numbers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CAT, LABEL, NUM, ROOT, build_matrices, fit_encoder, load_all, load_valid_decisions, split_frames, transform
from models import GlobalGBM, KNN, KernelNW, Partition

OUT = ROOT / "experiments2"
OUT.mkdir(exist_ok=True)
PARAMS = json.load(open(ROOT / "data" / "processed" / "sim_params.json", encoding="utf-8"))
BASE = {s["sku_id"]: s["base_daily_demand"] for s in PARAMS["skus"]}
EPS = {s["sku_id"]: s["elasticity"] for s in PARAMS["skus"]}
SHARE = {s["slot_id"]: s["demand_share"] for s in PARAMS["slots"]}
KAPPA, K_DISP, MARGIN = 0.12, 12.0, 0.15
DISCOUNTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

allrows = load_all()
valid = load_valid_decisions()
tr, va, te = split_frames(valid)
Xtr, Xva, Xte, names = build_matrices(tr, va, te)
ytr = tr[LABEL].values
num_off = len(names) - len(NUM)
ohe, sc = fit_encoder(tr)
mu_d, sd_d = float(sc.mean_[1]), float(sc.scale_[1])
mu_i, sd_i = float(sc.mean_[2]), float(sc.scale_[2])

# full test rows (all seven slots) and their feature matrix
full_test = allrows[allrows.split == "test"].copy().reset_index(drop=True)
Xfull = transform(full_test, ohe, sc)

# retrain the four model families with the validation-selected configurations
gbm = GlobalGBM(n_estimators=400, learning_rate=0.05, num_leaves=31).fit(Xtr, ytr)
CAT2 = ["store_id", "sku_id", "slot_key", "weekday_key", "weather"]
NUM2 = ["list_price", "discount_rate", "inventory_start"]
ohe2 = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[CAT2])
sc2 = StandardScaler().fit(tr[NUM2].astype(float))


def x2(df):
    return np.hstack([ohe2.transform(df[CAT2]), sc2.transform(df[NUM2].astype(float))])


knn = KNeighborsRegressor(n_neighbors=50, weights="uniform", n_jobs=-1).fit(x2(tr), ytr)
ker = KernelNW(h=0.6, cols=(num_off + 1, num_off + 2)).fit(Xtr, ytr, tr)
par = Partition(["sku_id", "slot_id", "discount_bin"]).fit(tr, ytr)


def price_term(a: float, sku: str) -> float:
    return (a ** (-EPS[sku])) * (1 + KAPPA * (1 - a))


# implied day-store factor from all valid rows (train/val/test), using conditional means
v = valid.copy()
v["_pt"] = [price_term(a, s) for a, s in zip(v.discount_rate, v.sku_id)]
v["_f"] = v["demand_mean_latent"] / (v.sku_id.map(BASE) * v.slot_id.map(SHARE) * v._pt)
factor = v.groupby(["date", "store_id"])["_f"].median().to_dict()
fallback = v.groupby("store_id")["_f"].median().to_dict()


def mu_for(row, a: float, inv: float) -> float:
    if int(row["action_valid"]) == 1 and float(row["demand_mean_latent"]) > 0:
        a_log = float(row["discount_rate"])
        return float(row["demand_mean_latent"]) * price_term(a, row["sku_id"]) / price_term(a_log, row["sku_id"])
    f = factor.get((row["date"], row["store_id"]), fallback.get(row["store_id"], 1.0))
    return float(f * BASE[row["sku_id"]] * SHARE[int(row["slot_id"])] * price_term(a, row["sku_id"]))


def state(row, idx, inv, a):
    Z = Xfull[idx].reshape(1, -1).copy()
    Z[0, num_off + 1] = (a - mu_d) / sd_d
    Z[0, num_off + 2] = (inv - mu_i) / sd_i
    dfc = row.to_frame().T.copy()
    dfc["inventory_start"] = inv
    dfc["discount_rate"] = a
    dfc["discount_bin"] = str(pd.cut([a], [-0.01, 0.7, 0.85, 1.01], labels=["deep", "mid", "full"])[0])
    return Z, dfc


def feasible_discounts(row) -> list[float]:
    return [a for a in DISCOUNTS if round(row["list_price"] * a, 1) >= row["unit_cost"] * (1 + MARGIN)] or [1.0]


def choose(row, idx, inv, avail, init_inv, policy):
    slot = int(row["slot_id"])
    cands = feasible_discounts(row)
    if policy == "logged":
        return float(row["discount_rate"]) if int(row["action_valid"]) == 1 else 1.0
    if policy == "status_quo":
        return 0.8 if slot >= 6 else 1.0
    if policy == "tiered_rule":
        # Guardrail: hold full price in slots 1-5; clear by remaining inventory ratio in slots 6-7
        if slot <= 5:
            return 1.0
        ratio = inv / max(init_inv, 1)
        if slot == 6:
            target = 0.7 if ratio > 0.4 else (0.8 if ratio >= 0.2 else 0.9)
        else:
            target = 0.5 if ratio > 0.4 else (0.7 if ratio >= 0.2 else 0.8)
        # Respect margin floor: pick smallest feasible discount >= target
        valid_ge = [a for a in cands if a >= target - 1e-9]
        return min(valid_ge) if valid_ge else min(cands)

    # Guardrail + model policies hold full price in slots 1-5 and use model in slots 6-7
    if policy in ("guardrail_gbm", "guardrail_knn") and slot <= 5:
        return 1.0

    fam = {
        "myopic_gbm": "gbm",
        "myopic_knn": "knn",
        "myopic_kernel": "kernel",
        "myopic_part": "part",
        "guardrail_gbm": "gbm",
        "guardrail_knn": "knn",
    }[policy]
    model = {"gbm": gbm, "knn": knn, "kernel": ker, "part": par}[fam]
    best_a, best_v = 1.0, -1e18
    for a in cands:
        Z, dfc = state(row, idx, inv, a)
        if fam == "knn":
            pred = knn.predict(x2(dfc))[0]
        elif fam == "kernel":
            pred = model.predict(Z, dfc)[0]
        elif fam == "part":
            pred = model.predict(dfc)[0]
        else:
            pred = model.predict(Z)[0]
        val = min(float(pred), avail) * (round(row["list_price"] * a, 1) - row["unit_cost"])
        if val > best_v:
            best_a, best_v = a, val
    return best_a


rng = np.random.default_rng(7)
u = pd.Series(rng.random(len(full_test)),
              index=full_test[["date", "store_id", "sku_id", "slot_id"]].astype(str).agg("|".join, axis=1)).groupby(level=0).first()

policies = [
    "logged",
    "status_quo",
    "tiered_rule",
    "guardrail_gbm",
    "guardrail_knn",
    "myopic_gbm",
    "myopic_knn",
    "myopic_kernel",
    "myopic_part",
]
detail, checks = [], []
inv_min, inv_max = float(tr.inventory_start.min()), float(tr.inventory_start.max())
for pol in policies:
    profit = rev = 0.0
    sold_u = waste_u = prod_u = 0
    n_dec = n_censor = n_sellout = n_ood = 0
    disc_sum = 0.0
    for (date, store, sku), g in full_test.groupby(["date", "store_id", "sku_id"], sort=False):
        g = g.sort_values("slot_id")
        init_inv = int(g.iloc[0]["inventory_start"])
        inv = init_inv
        prod_u += inv
        cost, listp = float(g.iloc[0]["unit_cost"]), float(g.iloc[0]["list_price"])
        for pos, (idx, row) in enumerate(g.iterrows()):
            remain = float(row["shelf_life_remaining_h"])
            expired = inv if remain <= 0 else 0
            avail = inv - expired
            if avail <= 0:
                waste_u += expired
                profit -= cost * expired  # Fix: deduct cost of mid-day expired units
                inv = 0
                continue
            a = choose(row, idx, inv, avail, init_inv, pol)
            price = round(listp * a, 1)
            mu = max(mu_for(row, a, inv), 1e-6)
            uu = float(u.loc[f"{date}|{store}|{sku}|{row['slot_id']}"])
            demand = max(int(nbinom.ppf(uu, K_DISP, K_DISP / (K_DISP + mu))), 0)
            sold = min(demand, avail)
            ending = avail - sold
            waste = expired + (ending if pos == len(g) - 1 else 0)
            profit += price * sold - cost * sold - cost * waste
            rev += price * sold
            sold_u += sold
            waste_u += waste
            n_dec += 1
            n_ood += int(inv < inv_min or inv > inv_max)
            n_censor += int(demand > avail)
            n_sellout += int(ending == 0)
            disc_sum += a
            if len(checks) < 3:
                checks.append({"policy": pol, "slot": int(row["slot_id"]), "replay_inv": inv,
                               "feature_inv": float(state(row, idx, inv, a)[1]["inventory_start"].iloc[0])})
            inv = ending
    detail.append({
        "policy": pol, "profit": round(profit, 1), "revenue": round(rev, 1),
        "margin": round(profit / rev, 4) if rev else None,
        "units_sold": sold_u, "units_waste": waste_u,
        "waste_rate": round(waste_u / max(prod_u, 1), 4),
        "censor_rate": round(n_censor / max(len(full_test), 1), 4),
        "sellout_rate": round(n_sellout / max(len(full_test), 1), 4),
        "ood_inv_share": round(n_ood / max(n_dec, 1), 4),
        "mean_discount": round(disc_sum / max(n_dec, 1), 4),
        "n_decisions": n_dec, "n_slots": int(len(full_test)),
        "units_produced": prod_u,
    })

det = pd.DataFrame(detail)
det.to_csv(OUT / "pricing_results.csv", index=False, encoding="utf-8-sig")
det[["policy", "profit"]].to_csv(OUT / "pricing_profit.csv", index=False, encoding="utf-8-sig")
json.dump({"results": det.to_dict(orient="records"), "checks": checks},
          open(OUT / "pricing.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(det.to_string(index=False))
print("\nimplied total cost (revenue - profit):")
print((det["revenue"] - det["profit"]).round(2).to_list())
print("\nstate-feature checks:", checks)
