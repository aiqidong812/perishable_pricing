"""30-day cost-conserved pricing replay comparing frozen Assignment 4 GAM & LightGBM
against status_quo, logged, and tiered_rule baselines.

Uses the exact same 7-slot state-consistent replay engine, common random numbers
(seed=7), and mid-day expiry cost conservation as Assignment 2 (assignment2_review).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import nbinom

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src4.data import LABEL, design, design_ohe, make_codes, prepare
from src4.models import GAMModel

OUT = ROOT / "experiments4" / "results"
OUT.mkdir(parents=True, exist_ok=True)

PARAMS = json.load(open(ROOT / "data" / "processed" / "sim_params.json", encoding="utf-8"))
BASE = {s["sku_id"]: s["base_daily_demand"] for s in PARAMS["skus"]}
EPS = {s["sku_id"]: s["elasticity"] for s in PARAMS["skus"]}
SHARE = {s["slot_id"]: s["demand_share"] for s in PARAMS["slots"]}
KAPPA, K_DISP, MARGIN = 0.12, 12.0, 0.15
DISCOUNTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]


def price_term(a: float, sku: str) -> float:
    return (a ** (-EPS[sku])) * (1 + KAPPA * (1 - a))


def main():
    allrows, valid, tr, va, te = prepare()
    codes = make_codes(tr)
    Xtr_gam, _ = design(tr, codes)
    ytr = tr[LABEL].astype(float).to_numpy()

    # Frozen Assignment 4 Poisson GAM (lam=100, additive, n_splines=(8,10,8,10))
    gam = GAMModel(family="poisson", lam=100.0, interaction=False, n_splines=(8, 10, 8, 10)).fit(Xtr_gam, ytr)

    # Frozen Assignment 4 LightGBM (from selection_candidates.csv top row)
    Xtr_ohe, Xva_ohe, _, ohe, _ = design_ohe(tr, va, te)
    lgbm = LGBMRegressor(
        objective="regression_l1",
        n_estimators=201,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=20261218,
        verbose=-1,
    ).fit(Xtr_ohe, ytr)

    # Full test rows (all 7 slots, 3,360 rows)
    full_test = allrows[allrows["split"] == "test"].copy().reset_index(drop=True)
    Xfull_gam, _ = design(full_test, codes)
    Xfull_ohe = np.column_stack([
        full_test[["discount_rate", "inventory_start", "shelf_life_remaining_h", "demand_forecast"]].astype(float).to_numpy(),
        ohe.transform(full_test[["sku_id", "store_id", "slot_id", "is_weekend", "weather"]]),
    ])

    # Implied day-store factor from all valid rows (matching Assignment 2 exactly)
    v = valid.copy()
    v["_pt"] = [price_term(a, s) for a, s in zip(v["discount_rate"], v["sku_id"])]
    v["_f"] = v["demand_mean_latent"] / (v["sku_id"].map(BASE) * v["slot_id"].astype(int).map(SHARE) * v["_pt"])
    factor = v.groupby(["date", "store_id"])["_f"].median().to_dict()
    fallback = v.groupby("store_id")["_f"].median().to_dict()

    def mu_for(row, a: float) -> float:
        if int(row["action_valid"]) == 1 and float(row["demand_mean_latent"]) > 0:
            a_log = float(row["discount_rate"])
            return float(row["demand_mean_latent"]) * price_term(a, row["sku_id"]) / price_term(a_log, row["sku_id"])
        f = factor.get((row["date"], row["store_id"]), fallback.get(row["store_id"], 1.0))
        return float(f * BASE[row["sku_id"]] * SHARE[int(row["slot_id"])] * price_term(a, row["sku_id"]))

    def feasible_discounts(row) -> list[float]:
        return [a for a in DISCOUNTS if round(row["list_price"] * a, 1) >= row["unit_cost"] * (1 + MARGIN)] or [1.0]

    def choose(row, idx: int, inv: int, avail: int, init_inv: int, policy: str) -> float:
        slot = int(row["slot_id"])
        cands = feasible_discounts(row)
        if policy == "logged":
            return float(row["discount_rate"]) if int(row["action_valid"]) == 1 else 1.0
        if policy == "status_quo":
            return 0.8 if slot >= 6 else 1.0
        if policy == "tiered_rule":
            if slot <= 5:
                return 1.0
            ratio = inv / max(init_inv, 1)
            if slot == 6:
                target = 0.7 if ratio > 0.4 else (0.8 if ratio >= 0.2 else 0.9)
            else:
                target = 0.5 if ratio > 0.4 else (0.7 if ratio >= 0.2 else 0.8)
            valid_ge = [a for a in cands if a >= target - 1e-9]
            return min(valid_ge) if valid_ge else min(cands)

        if policy in ("guardrail_gam", "guardrail_lgbm") and slot <= 5:
            return 1.0

        use_gam = policy in ("myopic_gam", "guardrail_gam")
        # Batch candidate matrix for speed
        base_row = Xfull_gam[idx] if use_gam else Xfull_ohe[idx]
        M = np.tile(base_row, (len(cands), 1))
        M[:, 0] = cands  # discount_rate is column 0 in both design matrices
        M[:, 1] = float(inv)  # inventory_start is column 1 in both design matrices
        preds = gam.predict(M) if use_gam else np.clip(lgbm.predict(M), 0, None)

        best_a, best_v = 1.0, -1e18
        for a, pred in zip(cands, preds):
            val = min(float(pred), avail) * (round(row["list_price"] * a, 1) - row["unit_cost"])
            if val > best_v:
                best_a, best_v = a, val
        return best_a

    # Common random numbers identical to Assignment 2 (seed=7)
    rng = np.random.default_rng(7)
    keys = full_test[["date", "store_id", "sku_id", "slot_id"]].astype(str).agg("|".join, axis=1)
    u = pd.Series(rng.random(len(full_test)), index=keys).groupby(level=0).first()

    policies = [
        "tiered_rule",
        "guardrail_gam",
        "guardrail_lgbm",
        "status_quo",
        "logged",
        "myopic_gam",
        "myopic_lgbm",
    ]
    rows = []
    for pol in policies:
        profit = rev = 0.0
        sold_u = waste_u = prod_u = 0
        n_dec = 0
        disc_sum = 0.0
        for (date, store, sku), g in full_test.groupby(["date", "store_id", "sku_id"], sort=False):
            g = g.sort_values("slot_id", key=lambda s: s.astype(int))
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
                    profit -= cost * expired
                    inv = 0
                    continue
                a = choose(row, idx, inv, avail, init_inv, pol)
                price = round(listp * a, 1)
                mu = max(mu_for(row, a), 1e-6)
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
                disc_sum += a
                inv = ending
        rows.append({
            "policy": pol,
            "profit": round(profit, 1),
            "revenue": round(rev, 1),
            "implied_cost": round(rev - profit, 1),
            "diff_vs_status_quo": 0.0,
            "mean_discount": round(disc_sum / max(n_dec, 1), 4),
            "waste_rate": round(waste_u / max(prod_u, 1), 4),
        })

    df = pd.DataFrame(rows)
    sq_profit = float(df.loc[df["policy"] == "status_quo", "profit"].iloc[0])
    df["diff_vs_status_quo"] = (df["profit"] - sq_profit).round(1)
    df = df.sort_values("profit", ascending=False).reset_index(drop=True)
    df.to_csv(OUT / "gam_replay_results.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    # Assert strict cost conservation
    assert (df["implied_cost"] - 57434.4).abs().max() < 0.25, "Cost conservation violated!"
    print("\nCost conservation PASSED (all implied_cost == 57434.4)!")


if __name__ == "__main__":
    main()
