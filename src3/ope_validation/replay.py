"""Independent policy-replay simulator for assignment 3.

The module does not import or modify the A/B/C generators. It reimplements the
documented DGP with a policy interface and common random numbers:

* exogenous paths and initial inventory are shared across policies for a seed;
* one uniform demand quantile per SKU-slot is shared across policies;
* an action changes mu and therefore the demand draw, but not the underlying
  uniform;
* policies receive only deployable fields. The logging policy is the exception:
  it uses the simulator shock exactly as the original generator did, and is
  marked as an oracle/logging mechanism rather than a deployable policy.

Run ``python -m src3.ope_validation.replay`` from the repository root.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import nbinom, t as t_dist

ROOT = Path(__file__).resolve().parents[2]
B_LOG = ROOT / "data/processed/bakery_pricing_log_seed20250601.csv"
B_PARAMS = ROOT / "experiments3/results/sim_params_seed20250601.json"
OUT_DIR = ROOT / "experiments3/results/ope_validation"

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
TRANS = {
    "sunny": [0.62, 0.28, 0.10],
    "cloudy": [0.35, 0.45, 0.20],
    "rainy": [0.25, 0.45, 0.30],
}
STATES = ["sunny", "cloudy", "rainy"]


@dataclass(frozen=True)
class Episode:
    date: pd.Timestamp
    store_id: str
    sku_id: str
    inventory: int
    weather: str
    shock: float
    forecast: np.ndarray


def season_factor(date: pd.Timestamp) -> float:
    mf = date.month + (date.day - 1) / date.days_in_month
    return float(np.interp(mf, ANCHOR_MONTH, ANCHOR_FACTOR))


def load_metadata() -> Tuple[dict, dict, pd.DataFrame]:
    params = json.loads(B_PARAMS.read_text(encoding="utf-8"))
    sku = {s["sku_id"]: s for s in params["skus"]}
    store = {s["id"]: s["demand_factor"] for s in params["stores"]}
    log = pd.read_csv(B_LOG, encoding="utf-8-sig", parse_dates=["date"])
    return params, sku, store


def build_episodes(mode: str, sku: dict, store: dict, log: pd.DataFrame) -> List[Episode]:
    test = log[log["split"] == "test"].copy()
    test = test.sort_values(["date", "store_id", "sku_id", "slot_id"])
    episodes = []
    for (date, store_id, sku_id), g in test.groupby(["date", "store_id", "sku_id"], sort=True):
        first = g.iloc[0]
        p = sku[sku_id]
        # Forecast is fixed from B, so it cannot respond to the candidate policy.
        fc = np.zeros(7)
        for r in g.itertuples(index=False):
            fc[int(r.slot_id) - 1] = float(r.demand_forecast)
        if mode == "b_conditional":
            inventory = int(first["inventory_start"])
            weather = str(first["weather"])
            shock = float(first["daily_shock"])
        else:
            # DGP mode: exogenous draws are made in simulate(); placeholders.
            inventory = -1
            weather = ""
            shock = float("nan")
        episodes.append(Episode(date, store_id, sku_id, inventory, weather, shock, fc))
    return episodes


def feasible_actions(list_price: float, cost: float, margin: float = 0.15) -> List[int]:
    return [
        j for j in range(len(DISCOUNTS))
        if round(list_price * DISCOUNTS[j], 1) >= cost * (1.0 + margin)
    ]


def nearest_feasible(target_discount: float, feasible: Sequence[int]) -> int:
    return int(min(feasible, key=lambda j: abs(DISCOUNTS[j] - target_discount)))


def rule_action(
    policy: str,
    *,
    available: int,
    remain: float,
    shelf: float,
    base: float,
    list_price: float,
    cost: float,
    slot: int,
    day_mult: float,
    forecast_rest: float,
    shock: float,
    epsilon: float,
    u_explore: float,
    u_choice: float,
) -> Tuple[int, float]:
    """Return (action index, target/rule action probability).

    ``action_prob`` is the probability of the sampled action under the policy.
    For deterministic rules this is a point mass; for the logging policy it is
    the epsilon-mixture used by the original generator.
    """
    feasible = feasible_actions(list_price, cost)
    if policy == "behavior":
        urgency = 1.0 - max(remain, 0.0) / shelf
        expected_rest = base * day_mult * float(SLOT_SHARE[slot:].sum())
        pressure = available / max(expected_rest, 1.0)
        ut = np.clip((urgency - 0.30) / 0.70, 0.0, 1.0)
        pt = np.clip(np.log(max(pressure, 1e-9)), 0.0, 1.5) / 1.5
        raw = float(np.clip(1.0 - 0.55 * ut - 0.12 * pt, 0.4, 1.0))
        nearest = nearest_feasible(raw, feasible)
        if u_explore < epsilon:
            action = int(feasible[min(int(u_choice * len(feasible)), len(feasible) - 1)])
        else:
            action = nearest
        prob = (1.0 - epsilon) * (1.0 if action == nearest else 0.0) + epsilon / len(feasible)
        return action, float(prob)

    if policy == "fixed_09":
        target = 0.9
    elif policy == "time_rule":
        target = [1.0, 1.0, 0.95, 0.9, 0.8, 0.7, 0.6][slot]
    elif policy == "dynamic":
        # Deployable: current inventory, remaining shelf life, and a fixed
        # forecast from prior sales. No daily_shock or latent demand.
        pressure = available / max(forecast_rest, 1.0)
        urgency = 1.0 - max(remain, 0.0) / shelf
        ut = np.clip((urgency - 0.25) / 0.75, 0.0, 1.0)
        pt = np.clip(np.log(max(pressure, 1e-9)), 0.0, 1.5) / 1.5
        target = float(np.clip(1.0 - 0.50 * ut - 0.28 * pt, 0.4, 1.0))
    else:
        raise ValueError(policy)

    rule = nearest_feasible(target, feasible)
    # Target policies are epsilon-soft so that the OPE overlap is not exactly
    # zero by construction. True values use the same distribution.
    if u_explore < epsilon:
        action = int(feasible[min(int(u_choice * len(feasible)), len(feasible) - 1)])
    else:
        action = rule
    prob = (1.0 - epsilon) * (1.0 if action == rule else 0.0) + epsilon / len(feasible)
    return action, float(prob)


def simulate_seed(
    seed: int,
    episodes: Sequence[Episode],
    *,
    mode: str,
    sku: dict,
    store: dict,
    policy: str,
    epsilon: float,
    collect_rows: bool = False,
) -> Tuple[dict, pd.DataFrame | None]:
    # Independent streams: exogenous/action uniforms and demand uniforms.
    exo_rng = np.random.default_rng(seed * 2 + 1)
    dem_rng = np.random.default_rng(seed * 2 + 2)
    act_rng = np.random.default_rng(seed * 2 + 3)
    # Pre-generate every random number before any policy-dependent branching.
    # This keeps the same demand quantile aligned across policies even when one
    # policy stocks out earlier than another.
    demand_u = dem_rng.uniform(1e-9, 1.0 - 1e-9, size=(len(episodes), 7))
    act_explore = act_rng.random(size=(len(episodes), 7))
    act_choice = act_rng.random(size=(len(episodes), 7))

    # Weather path is shared for all policies in DGP mode.
    weather = ["sunny"]
    for _ in range(1, 180):
        weather.append(str(exo_rng.choice(STATES, p=TRANS[weather[-1]])))
    test_positions = list(range(150, 180))
    test_dates = sorted({e.date for e in episodes})

    totals = dict(
        profit=0.0, revenue=0.0, cogs=0.0, waste_cost=0.0,
        produced=0, sold=0, waste=0, valid_slots=0, stockout_slots=0,
    )
    rows = []
    for ep_i, ep in enumerate(episodes):
        p = sku[ep.sku_id]
        base = float(p["base_daily_demand"])
        list_price = float(p["list_price"])
        cost = round(list_price * float(p["cost_ratio"]), 2)
        shelf = float(p["shelf_life_hours"])
        d_i = test_positions[test_dates.index(ep.date)]
        if mode == "b_conditional":
            weather_d = ep.weather
            shock = ep.shock
            inventory = ep.inventory
        else:
            weather_d = weather[d_i]
            shock = float(np.exp(exo_rng.normal(0, 0.10)))
            window = sum(SLOT_SHARE[i] for i, (_, sh, _) in enumerate(
                [(1, 7, 9), (2, 9, 11), (3, 11, 13), (4, 13, 15), (5, 15, 17), (6, 17, 19), (7, 19, 21)]
            ) if shelf - (sh - 7) > 0)
            safety = exo_rng.uniform(0.12, 0.38)
            prod_noise = float(np.exp(exo_rng.normal(0, 0.18)))
            inventory = int(max(round(
                base * store[ep.store_id] * DOW[ep.date.dayofweek] * season_factor(ep.date)
                * WEATHER_F[weather_d] * window * (1 + safety) * prod_noise
            ), 0))

        day_mult = (
            store[ep.store_id] * DOW[ep.date.dayofweek] * season_factor(ep.date)
            * WEATHER_F[weather_d] * shock
        )
        forecast_cum = np.cumsum(ep.forecast[::-1])[::-1]
        for t, (slot_id, sh, _) in enumerate(
            [(1, 7, 9), (2, 9, 11), (3, 11, 13), (4, 13, 15), (5, 15, 17), (6, 17, 19), (7, 19, 21)]
        ):
            remain = shelf - (sh - 7)
            inv_start = inventory
            expired = inv_start if remain <= 0 else 0
            available = inv_start - expired
            if available <= 0:
                # Match the original generator: no action and no demand draw.
                waste = expired
                waste_cost = cost * waste
                profit = -waste_cost
                totals["profit"] += profit
                totals["waste_cost"] += waste_cost
                totals["waste"] += waste
                if collect_rows:
                    rows.append(dict(
                        date=ep.date, store_id=ep.store_id, sku_id=ep.sku_id, slot_id=slot_id,
                        policy=policy, inventory_start=inv_start, shelf_life_remaining_h=max(remain, 0),
                        discount_rate=1.0, action_valid=0, demand=0, sold=0, expired=expired,
                        ending_inventory=0, waste_units=waste, revenue=0.0, cogs=0.0,
                        waste_cost=waste_cost, profit=profit, stockout=0,
                    ))
                inventory = 0
                continue

            action, _ = rule_action(
                policy, available=available, remain=remain, shelf=shelf, base=base,
                list_price=list_price, cost=cost, slot=t, day_mult=day_mult,
                forecast_rest=float(forecast_cum[t]), shock=shock,
                epsilon=epsilon,
                u_explore=float(act_explore[ep_i, t]),
                u_choice=float(act_choice[ep_i, t]),
            )
            disc = float(DISCOUNTS[action])
            price = round(list_price * disc, 1)
            mu = base * day_mult * float(SLOT_SHARE[t])
            mu *= (price / list_price) ** (-float(p["elasticity"]))
            mu *= 1.0 + 0.12 * (1.0 - disc)
            mu = float(max(mu, 1e-6))
            pp = 12.0 / (12.0 + mu)
            u = float(demand_u[ep_i, t])
            demand = int(nbinom.ppf(u, 12.0, pp))
            sold = int(min(demand, available))
            ending = int(available - sold)
            waste = int(expired + (ending if t == 6 else 0))
            waste_cost = cost * waste
            revenue = price * sold
            cogs = cost * sold
            profit = revenue - cogs - waste_cost
            totals["profit"] += profit
            totals["revenue"] += revenue
            totals["cogs"] += cogs
            totals["waste_cost"] += waste_cost
            totals["produced"] += inv_start if t == 0 else 0
            totals["sold"] += sold
            totals["waste"] += waste
            totals["valid_slots"] += 1
            totals["stockout_slots"] += int(available > 0 and ending == 0)
            if collect_rows:
                rows.append(dict(
                    date=ep.date, store_id=ep.store_id, sku_id=ep.sku_id, slot_id=slot_id,
                    policy=policy, inventory_start=inv_start, shelf_life_remaining_h=max(remain, 0),
                    discount_rate=disc, action_valid=1, demand=demand, sold=sold, expired=expired,
                    ending_inventory=ending, waste_units=waste, revenue=revenue, cogs=cogs,
                    waste_cost=waste_cost, profit=profit, stockout=int(available > 0 and ending == 0),
                ))
            inventory = ending
    totals["waste_rate"] = totals["waste"] / max(totals["produced"], 1)
    totals["stockout_rate"] = totals["stockout_slots"] / max(totals["valid_slots"], 1)
    totals["gross_margin"] = totals["profit"] / max(totals["revenue"], 1e-9)
    return totals, (pd.DataFrame(rows) if collect_rows else None)


def summarize(seed_values: pd.DataFrame, observed: dict) -> Tuple[pd.DataFrame, dict]:
    rows = []
    for policy, g in seed_values.groupby("policy", sort=False):
        x = g["profit"].to_numpy(dtype=float)
        n = len(x)
        mean = float(x.mean())
        se = float(x.std(ddof=1) / np.sqrt(n))
        crit = float(t_dist.ppf(0.975, n - 1))
        rows.append(dict(
            policy=policy, n_seeds=n, mean_profit=mean, se_profit=se,
            ci_low=mean - crit * se, ci_high=mean + crit * se,
            mean_revenue=float(g["revenue"].mean()),
            mean_cogs=float(g["cogs"].mean()),
            mean_waste_cost=float(g["waste_cost"].mean()),
            mean_waste_rate=float(g["waste_rate"].mean()),
            mean_stockout_rate=float(g["stockout_rate"].mean()),
            mean_produced=float(g["produced"].mean()),
            mean_sold=float(g["sold"].mean()),
            mean_gross_margin=float(g["gross_margin"].mean()),
        ))
    summary = pd.DataFrame(rows)
    # Paired difference against behavior.
    piv = seed_values.pivot(index="seed", columns="policy", values="profit")
    diffs = {}
    if "behavior" in piv:
        for p in piv.columns:
            if p == "behavior":
                continue
            d = (piv[p] - piv["behavior"]).to_numpy(dtype=float)
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            crit = float(t_dist.ppf(0.975, len(d) - 1))
            diffs[p] = dict(
                mean_diff=float(d.mean()), se=se,
                ci_low=float(d.mean() - crit * se), ci_high=float(d.mean() + crit * se),
            )
    diag = {
        "observed_B": observed,
        "paired_differences_vs_behavior": diffs,
        "n_episodes": int(seed_values["n_episodes"].iloc[0]),
    }
    return summary, diag


def observed_b(log: pd.DataFrame) -> dict:
    test = log[log["split"] == "test"]
    return {
        "profit": float(test["profit"].sum()),
        "revenue": float(test["revenue"].sum()),
        "cogs": float(test["cogs"].sum()),
        "waste_cost": float(test["waste_cost"].sum()),
        "produced": int(test.loc[test["slot_id"] == 1, "inventory_start"].sum()),
        "sold": int(test["units_sold"].sum()),
        "waste": int(test["waste_units"].sum()),
        "valid_slots": int(test["action_valid"].sum()),
        "stockout_slots": int(test["stockout_flag"].sum()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    params, sku, store = load_metadata()
    log = pd.read_csv(B_LOG, encoding="utf-8-sig", parse_dates=["date"])
    observed = observed_b(log)
    n_seeds = int(__import__("os").environ.get("OPE_SEEDS", "200"))
    policies = [
        ("behavior", 0.15),
        ("fixed_09", 0.10),
        ("time_rule", 0.10),
        ("dynamic", 0.10),
    ]
    all_out = {}
    for mode in ("dgp", "b_conditional"):
        episodes = build_episodes(mode, sku, store, log)
        records = []
        for seed in range(1, n_seeds + 1):
            for policy, eps in policies:
                tot, _ = simulate_seed(
                    seed, episodes, mode=mode, sku=sku, store=store,
                    policy=policy, epsilon=eps,
                )
                rec = {"seed": seed, "policy": policy, "n_episodes": len(episodes)}
                rec.update(tot)
                records.append(rec)
        sv = pd.DataFrame(records)
        summary, diag = summarize(sv, observed)
        beh = summary[summary["policy"] == "behavior"].iloc[0]
        diag["behavior_ci_contains_observed_B"] = bool(
            beh["ci_low"] <= observed["profit"] <= beh["ci_high"]
        )
        prod = sv.pivot(index="seed", columns="policy", values="produced")
        diag["common_produced_units_across_policies"] = bool(
            (prod.nunique(axis=1) == 1).all()
        )
        sv.to_csv(OUT_DIR / f"phase2_seed_values_{mode}.csv", index=False)
        summary.to_csv(OUT_DIR / f"phase2_policy_values_{mode}.csv", index=False)
        # Deterministic replay check: same seed twice and two policies must share
        # the same exogenous path (checked by construction; record a direct run).
        a, _ = simulate_seed(7, episodes, mode=mode, sku=sku, store=store, policy="dynamic", epsilon=0.10)
        b, _ = simulate_seed(7, episodes, mode=mode, sku=sku, store=store, policy="dynamic", epsilon=0.10)
        diag.update({
            "mode": mode,
            "n_seeds": n_seeds,
            "test_dates": sorted({str(e.date.date()) for e in episodes}),
            "episodes_per_seed": len(episodes),
            "same_seed_replay_identical": bool(a == b),
            "crn_design": "shared exogenous path and one demand uniform per SKU-slot across policies",
        })
        all_out[mode] = diag
        print(f"\n{mode}:")
        print(summary.round(3).to_string(index=False))
        print("paired:", json.dumps(diag["paired_differences_vs_behavior"], ensure_ascii=False))
        print("observed B:", json.dumps(observed, ensure_ascii=False))
    (OUT_DIR / "phase2_diagnostics.json").write_text(
        json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
