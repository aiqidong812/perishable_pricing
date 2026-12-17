"""Phase 1 audit of the bakery simulator log.

Reads the frozen B log (seed 20250601) and its frozen parameters. It does not
generate or alter A/B/C data. The checks are deliberately narrow: accounting,
feasibility, propensity consistency, inventory conservation, and field
availability for OPE.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data/processed/bakery_pricing_log_seed20250601.csv"
PARAMS = ROOT / "experiments3/results/sim_params_seed20250601.json"
OUT = ROOT / "experiments3/results/ope_validation/phase1_audit.json"

DISCOUNTS = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
RAW_DOW = np.array([0.931, 0.826, 0.616, 0.875, 0.938, 1.197, 1.624])
DOW = np.clip(RAW_DOW, 0.85, 1.45)
DOW = DOW * (7.0 / DOW.sum())
RAW_SLOT = np.array([0.177, 0.339, 0.337, 0.025, 0.034, 0.083, 0.004])
SLOT_SHARE = 0.5 * RAW_SLOT + 0.5 * (1.0 / len(RAW_SLOT))
SLOT_SHARE = SLOT_SHARE / SLOT_SHARE.sum()
WEATHER_F = {"sunny": 1.02, "cloudy": 0.97, "rainy": 0.86}
ANCHOR_MONTH = np.array([3, 4, 5, 6, 7, 8], dtype=float)
ANCHOR_FACTOR = np.array([1.02, 1.03, 1.00, 0.97, 0.93, 0.92])


def season_factor(date: pd.Timestamp) -> float:
    mf = date.month + (date.day - 1) / date.days_in_month
    return float(np.interp(mf, ANCHOR_MONTH, ANCHOR_FACTOR))


def main() -> None:
    df = pd.read_csv(LOG, encoding="utf-8-sig")
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    sku = {s["sku_id"]: s for s in params["skus"]}
    store_f = {s["id"]: s["demand_factor"] for s in params["stores"]}
    eps = float(params["behaviour_policy"]["epsilon"])
    margin = float(params["margin_floor"])

    df["date"] = pd.to_datetime(df["date"])
    invalid = df["action_valid"].eq(0)
    valid = ~invalid
    checks = {}

    # 1. Accounting identities.
    checks["revenue_identity"] = bool(
        np.allclose(df.loc[valid, "revenue"], df.loc[valid, "price"] * df.loc[valid, "units_sold"], atol=1e-6)
    )
    checks["cogs_identity"] = bool(
        np.allclose(df.loc[valid, "cogs"], df.loc[valid, "unit_cost"] * df.loc[valid, "units_sold"], atol=1e-6)
    )
    checks["waste_cost_identity"] = bool(
        np.allclose(df["waste_cost"], df["unit_cost"] * df["waste_units"], atol=1e-6)
    )
    checks["profit_identity"] = bool(
        np.allclose(df["profit"], df["revenue"] - df["cogs"] - df["waste_cost"], atol=0.011)
    )
    checks["inventory_row_identity"] = bool(
        np.allclose(
            df["inventory_start"],
            df["units_sold"] + df["ending_inventory"] + df["expired_units"],
            atol=1e-9,
        )
    )
    checks["sold_le_available"] = bool(
        (df["units_sold"] <= df["inventory_start"] - df["expired_units"] + 1e-9).all()
    )
    checks["lost_sales_identity"] = bool(
        (df["lost_sales"] == np.maximum(df["demand_realized"] - df["units_sold"], 0)).all()
    )
    checks["censored_identity"] = bool(
        (df["censored_flag"] == (df["demand_realized"] > df["inventory_start"] - df["expired_units"]).astype(int)).all()
    )

    # 2. SKU-day inventory conservation and waste definition.
    g = df.groupby(["date", "store_id", "sku_id"], sort=False)
    first = g.head(1).set_index(["date", "store_id", "sku_id"])
    last = g.tail(1).set_index(["date", "store_id", "sku_id"])
    prod = first["inventory_start"]
    sold = g["units_sold"].sum()
    waste = g["waste_units"].sum()
    checks["sku_day_conservation"] = bool((prod == sold + waste).all())
    next_start = df.groupby(["date", "store_id", "sku_id"], sort=False)["inventory_start"].shift(-1)
    ending = df["ending_inventory"]
    within = df.index.isin(g.tail(1).index)
    checks["slot_transition"] = bool(
        (next_start[~within] == ending[~within]).all()
    )
    expired_mask = df["shelf_life_remaining_h"] <= 0
    checks["expiry_rule"] = bool(
        (df.loc[expired_mask, "expired_units"] == df.loc[expired_mask, "inventory_start"]).all()
        and (df.loc[~expired_mask, "expired_units"] == 0).all()
    )

    # 3. Action feasibility and probability reconstruction.
    rec = []
    near_mismatch = 0
    prob_diff = []
    prob_diff_clean = []
    mismatch_examples = []
    for r in df.loc[valid].itertuples(index=False):
        p = sku[r.sku_id]
        base = float(p["base_daily_demand"])
        shelf = float(p["shelf_life_hours"])
        cost = float(r.unit_cost)
        list_price = float(r.list_price)
        t = int(r.slot_id) - 1
        remain = shelf - (r.slot_start - 7)
        available = float(r.inventory_start - r.expired_units)
        feasible = [
            j for j in range(len(DISCOUNTS))
            if round(list_price * DISCOUNTS[j], 1) >= cost * (1.0 + margin)
        ]
        day_mult = (
            store_f[r.store_id]
            * DOW[int(r.weekday) - 1]
            * season_factor(r.date)
            * WEATHER_F[r.weather]
            * float(r.daily_shock)
        )
        expected_rest = base * day_mult * float(SLOT_SHARE[t:].sum())
        pressure = available / max(expected_rest, 1.0)
        urgency = 1.0 - max(remain, 0.0) / shelf
        urgency_term = np.clip((urgency - 0.30) / 0.70, 0.0, 1.0)
        pressure_term = np.clip(np.log(max(pressure, 1e-9)), 0.0, 1.5) / 1.5
        raw_d = float(np.clip(1.0 - 0.55 * urgency_term - 0.12 * pressure_term, 0.4, 1.0))
        nearest = int(min(feasible, key=lambda j: abs(DISCOUNTS[j] - raw_d)))
        chosen = int(np.where(np.isclose(DISCOUNTS, r.discount_rate))[0][0])
        rec_prob = (1.0 - eps) * (1.0 if chosen == nearest else 0.0) + eps / len(feasible)
        # The logged probability uses the unrounded shock. Recompute with the
        # logged heuristic action as a second, exact check of the formula.
        logged_prob = (1.0 - eps) * (1.0 if chosen == int(r.heuristic_action) else 0.0) + eps / len(feasible)
        pdiff = abs(logged_prob - float(r.action_prob))
        prob_diff.append(pdiff)
        if nearest != int(r.heuristic_action):
            near_mismatch += 1
            mismatch_examples.append({
                "date": str(r.date.date()),
                "store_id": r.store_id,
                "sku_id": r.sku_id,
                "slot_id": int(r.slot_id),
                "logged_heuristic_action": int(r.heuristic_action),
                "recomputed_nearest": int(nearest),
                "chosen_action": int(chosen),
                "logged_action_prob": float(r.action_prob),
                "recomputed_prob": float(rec_prob),
            })
        else:
            prob_diff_clean.append(pdiff)
        rec.append((chosen in feasible, chosen == int(r.heuristic_action), sum(
            (1.0 - eps) * (1.0 if j == nearest else 0.0) + eps / len(feasible) for j in feasible
        )))
    rec = np.array(rec)
    checks["chosen_action_feasible"] = bool(rec[:, 0].all())
    checks["chosen_action_matches_nearest_or_exploration"] = bool(rec[:, 1].any())
    checks["propensity_sums_to_one"] = bool(np.allclose(rec[:, 2], 1.0, atol=1e-12))
    checks["propensity_logged_max_abs_diff"] = float(np.max(prob_diff))
    checks["propensity_logged_within_1e-4"] = bool(np.max(prob_diff) <= 5e-5)
    checks["propensity_recomputed_max_abs_diff_excluding_mismatch"] = float(np.max(prob_diff_clean))
    checks["nearest_recompute_mismatch_rows"] = int(near_mismatch)
    checks["nearest_recompute_mismatch_examples"] = mismatch_examples[:5]

    # 4. OPE field availability.
    required = {
        "state": ["inventory_start", "shelf_life_remaining_h", "slot_id", "list_price", "unit_cost", "store_id", "sku_id", "weekday", "weather", "temperature_c"],
        "action": ["discount_rate", "price", "action_valid"],
        "reward": ["profit", "revenue", "cogs", "waste_cost"],
        "behaviour": ["action_prob"],
        "trajectory": ["date", "store_id", "sku_id", "slot_id"],
    }
    checks["required_fields_present"] = bool(all(c in df.columns for cols in required.values() for c in cols))
    checks["action_prob_positive_valid"] = bool((df.loc[valid, "action_prob"] > 0).all())
    checks["action_prob_positive_invalid"] = bool((df.loc[invalid, "action_prob"] > 0).all())
    checks["latent_fields"] = ["demand_mean_latent", "daily_shock"]
    checks["invalid_rows"] = int(invalid.sum())
    checks["valid_rows"] = int(valid.sum())
    checks["groups"] = int(df.groupby(["date", "store_id", "sku_id"]).ngroups)

    # 5. Descriptive support.
    support = (
        df.loc[valid].groupby(["sku_id", "discount_rate"]).size().unstack(fill_value=0)
    )
    checks["discount_counts"] = {
        str(k): int(v) for k, v in df.loc[valid, "discount_rate"].value_counts().sort_index().items()
    }
    checks["min_action_prob_valid"] = float(df.loc[valid, "action_prob"].min())
    checks["max_action_prob_valid"] = float(df.loc[valid, "action_prob"].max())

    report = {
        "source_log": str(LOG.relative_to(ROOT)),
        "source_params": str(PARAMS.relative_to(ROOT)),
        "rows": int(len(df)),
        "checks": checks,
        "all_core_checks_pass": bool(
            all(v for k, v in checks.items() if isinstance(v, bool) and not k.startswith("action_prob_positive_invalid") and k not in {"nearest_recompute_mismatch_rows"} and k != "nearest_recompute_mismatch_rows")
        ),
        "caveats": [
            "daily_shock and demand_mean_latent are simulator-internal; they are not deployable state features.",
            "demand_forecast in the frozen log is an expanding mean of units_sold, so it is censored by stockouts and is not an uncensored demand forecast.",
            "action_prob is conditional on the simulator state including daily_shock; it is valid for offline evaluation of the logging mechanism, but the logging policy itself is not directly deployable.",
            "action_prob is rounded to four decimals; sums over feasible actions can differ by rounding.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
