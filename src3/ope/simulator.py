"""Exploration-controlled logging simulator and independent policy replay.

The DGP is the one documented in ``scripts/05_simulate.py`` (same SKUs, prices,
slot shares, elasticities, negative-binomial demand, expiry and daily reset),
with three deliberate changes required by the OPE feasibility audit:

1. **Observable behavior policy.**  The logging rule computes ``expected_rest``
   from store / weekday / season / weather factors and the slot-share tail.
   The same-day demand shock ``daily_shock`` still multiplies realized demand
   but is *not* visible to the pricing rule.
2. **Exploration rate parameter.**  The logging policy draws with probability
   ``epsilon`` uniformly from the feasible action set; ``epsilon`` is a
   generator argument (0.15 / 0.30 / 0.50).
3. **Independent random streams and common random numbers.**  Environment
   draws (weather, temperature, store-day shocks, production noise), demand
   uniforms and policy uniforms use separate streams spawned from the seed.
   Given a seed, every exploration rate shares the same environment, demand
   quantiles and policy uniforms, so changing ``epsilon`` neither changes other
   random conditions nor the order of random-number consumption.

Each day (SKU-day) is an independent episode: inventory starts fresh every day
and ends at slot 7, where remaining units incur the clearance waste cost.  The
reward equals the simulator profit accounting at every slot.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from .policies import (
    DAILY_SHOCK_SIGMA,
    DISCOUNTS,
    DOW,
    MARGIN_MIN,
    NB_DISPERSION,
    N_ACTIONS,
    POLICY_VERSION,
    PROD_NOISE_SIGMA,
    PROMO_LIFT,
    SLOTS,
    SLOT_SHARE,
    STATES,
    STORES,
    TARGET_EPS,
    TRANS,
    WEATHER_F,
    SKU_TABLE,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "ope_experiments"
RESULTS_DIR = ROOT / "experiments3" / "results" / "ope"

START_DATE = pd.Timestamp("2024-03-01")
N_DAYS = 180
TRAIN_DAYS, VAL_DAYS, TEST_DAYS = 120, 30, 30
SPLIT_DAYS = (TRAIN_DAYS, TRAIN_DAYS + VAL_DAYS, N_DAYS)  # boundaries
MONTH_TEMP = {3: 9.0, 4: 13.0, 5: 18.0, 6: 23.0, 7: 27.0, 8: 26.0}


def _season_array(dates: pd.DatetimeIndex) -> np.ndarray:
    from .policies import season_factors
    return season_factors(dates)


def log_path(epsilon: float, seed: int, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"ope_log_eps{epsilon:.2f}_seed{seed}.csv.gz"


def meta_path(epsilon: float, seed: int, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"ope_log_eps{epsilon:.2f}_seed{seed}.meta.json"


def _usable_window_share(shelf: float) -> float:
    usable = [i for i, (_, sh, _) in enumerate(SLOTS) if shelf - (sh - 7) > 0]
    return float(SLOT_SHARE[usable].sum())


def generate_log(seed: int, behavior_epsilon: float, n_days: int = N_DAYS) -> Tuple[pd.DataFrame, dict]:
    """Generate one 180-day logging dataset with an observable behavior policy."""
    dates = pd.date_range(START_DATE, periods=n_days, freq="D")
    day_index = np.arange(1, n_days + 1)
    split = np.where(day_index <= TRAIN_DAYS, "train",
                     np.where(day_index <= TRAIN_DAYS + VAL_DAYS, "val", "test"))
    season = _season_array(dates)
    dow_f = DOW[dates.day_of_week.to_numpy()]

    ss = np.random.SeedSequence(int(seed))
    env_ss, dem_ss, beh_ss = ss.spawn(3)
    rng_env = np.random.default_rng(env_ss)
    rng_dem = np.random.default_rng(dem_ss)
    rng_beh = np.random.default_rng(beh_ss)

    # Environment stream: shared city weather, daily temperature, store-day
    # shocks (shared across SKUs of the same store-day, as in 05_simulate.py)
    # and production draws.
    weather: List[str] = []
    w = "sunny"
    for _ in range(n_days):
        weather.append(w)
        w = str(rng_env.choice(STATES, p=TRANS[w]))
    weather = np.array(weather)
    weather_f = np.array([WEATHER_F[x] for x in weather])
    temp = np.array([MONTH_TEMP[int(m)] for m in dates.month], dtype=float) + rng_env.normal(0, 2.0, n_days)

    n_stores, n_skus = len(STORES), len(SKU_TABLE)
    sku_ids = list(SKU_TABLE.keys())
    shocks = np.exp(rng_env.normal(0, DAILY_SHOCK_SIGMA, size=(n_stores, n_days)))
    safety = rng_env.uniform(0.12, 0.38, size=(n_stores, n_days, n_skus))
    prod_noise = np.exp(rng_env.normal(0, PROD_NOISE_SIGMA, size=(n_stores, n_days, n_skus)))

    # Demand stream and policy stream are pre-generated in a fixed order and do
    # not depend on epsilon, which makes the logs coupled across exploration
    # rates (common random numbers).
    demand_u = rng_dem.uniform(1e-9, 1.0 - 1e-9, size=(n_stores, n_days, n_skus, len(SLOTS)))
    u_explore = rng_beh.random(size=(n_stores, n_days, n_skus, len(SLOTS)))
    u_choice = rng_beh.random(size=(n_stores, n_days, n_skus, len(SLOTS)))

    # Online expanding-mean demand forecast per store x SKU x slot (uses only
    # previous days; day 1 falls back to base * slot_share, as in 05_simulate.py).
    hist_sum = np.zeros((n_stores, n_skus, len(SLOTS)))
    hist_cnt = np.zeros((n_stores, n_skus, len(SLOTS)), dtype=int)

    rows: List[dict] = []
    for si, (store_id, store_f) in enumerate(STORES):
        for di in range(n_days):
            day = dates[di]
            dow = int(day.day_of_week)
            dow_fac = float(dow_f[di])
            season_fac = float(season[di])
            w_fac = float(weather_f[di])
            shock = float(shocks[si, di])
            day_mult = store_f * dow_fac * season_fac * w_fac * shock
            obs_mult = store_f * dow_fac * season_fac * w_fac

            # forecast available at the start of the day (prior days only)
            fc_today = np.zeros((n_skus, len(SLOTS)))
            for ki, sku_id in enumerate(sku_ids):
                base = SKU_TABLE[sku_id]["base_daily_demand"]
                for t in range(len(SLOTS)):
                    fc_today[ki, t] = (
                        hist_sum[si, ki, t] / hist_cnt[si, ki, t]
                        if hist_cnt[si, ki, t] > 0 else base * float(SLOT_SHARE[t])
                    )
            sold_today = np.zeros((n_skus, len(SLOTS)), dtype=float)

            for ki, sku_id in enumerate(sku_ids):
                info = SKU_TABLE[sku_id]
                base = info["base_daily_demand"]
                list_price = info["list_price"]
                cost = info["unit_cost"]
                shelf = info["shelf_life_hours"]
                elast = info["elasticity"]
                window_share = _usable_window_share(shelf)
                qty = (base * store_f * dow_fac * season_fac * w_fac * window_share
                       * (1.0 + safety[si, di, ki]) * prod_noise[si, di, ki])
                inventory = int(max(round(qty), 0))
                feasible = np.array([
                    round(list_price * DISCOUNTS[j], 1) >= cost * (1.0 + MARGIN_MIN) - 1e-12
                    for j in range(N_ACTIONS)
                ])
                mask_int = int(sum(1 << j for j in range(N_ACTIONS) if feasible[j]))

                for t, (slot_id, sh, eh) in enumerate(SLOTS):
                    remain = shelf - (sh - 7)
                    inv_start = inventory
                    expired = inv_start if remain <= 0 else 0
                    available = inv_start - expired
                    fc = float(fc_today[ki, t])
                    base_row = dict(
                        date=day.date(), split=str(split[di]), store_id=store_id, sku_id=sku_id,
                        shelf_life_hours=shelf, slot_id=slot_id, weekday=dow + 1,
                        is_weekend=int(dow >= 5), weather=str(weather[di]),
                        temperature_c=round(float(temp[di]), 1),
                        list_price=list_price, unit_cost=cost,
                        inventory_start=inv_start, shelf_life_remaining_h=max(remain, 0),
                        expired_units=expired, demand_forecast=round(fc, 2),
                        feasible_mask=mask_int, behavior_epsilon=float(behavior_epsilon),
                        seed=int(seed),
                    )
                    if available <= 0:
                        waste = expired
                        waste_cost = cost * waste
                        rows.append(dict(
                            **base_row,
                            discount_rate=1.0, price=list_price, action_index=-1,
                            action_valid=0, action_prob=1.0, heuristic_action=-1,
                            demand_realized=0, units_sold=0, ending_inventory=0,
                            waste_units=waste, revenue=0.0, cogs=0.0,
                            waste_cost=round(waste_cost, 2), profit=round(-waste_cost, 2),
                            stockout_flag=0, censored_flag=0, daily_shock=round(shock, 4),
                        ))
                        inventory = 0
                        continue

                    # ---- observable behavior rule (no daily_shock) ----
                    urgency = 1.0 - max(remain, 0) / shelf
                    expected_rest = base * obs_mult * float(SLOT_SHARE[t:].sum())
                    pressure = available / max(expected_rest, 1.0)
                    util = np.clip((urgency - 0.30) / 0.70, 0.0, 1.0)
                    pt = np.clip(np.log(max(pressure, 1e-9)), 0.0, 1.5) / 1.5
                    raw_d = float(np.clip(1.0 - 0.55 * util - 0.12 * pt, 0.4, 1.0))
                    feas_idx = [j for j in range(N_ACTIONS) if feasible[j]]
                    nearest = int(min(feas_idx, key=lambda j: abs(DISCOUNTS[j] - raw_d)))
                    if float(u_explore[si, di, ki, t]) < behavior_epsilon:
                        choice = int(min(int(float(u_choice[si, di, ki, t]) * len(feas_idx)),
                                         len(feas_idx) - 1))
                        action = int(feas_idx[choice])
                    else:
                        action = nearest
                    disc = float(DISCOUNTS[action])
                    prob = (1.0 - behavior_epsilon) * (1.0 if action == nearest else 0.0) \
                        + behavior_epsilon / len(feas_idx)
                    price = round(list_price * disc, 1)

                    mu = base * day_mult * float(SLOT_SHARE[t])
                    mu *= (price / list_price) ** (-elast)
                    mu *= 1.0 + PROMO_LIFT * (1.0 - disc)
                    mu = float(max(mu, 1e-6))
                    p_nb = NB_DISPERSION / (NB_DISPERSION + mu)
                    demand = int(nbinom.ppf(float(demand_u[si, di, ki, t]), NB_DISPERSION, p_nb))
                    sold = int(min(demand, available))
                    ending = int(available - sold)
                    waste = int(expired + (ending if t == len(SLOTS) - 1 else 0))
                    waste_cost = cost * waste
                    revenue = price * sold
                    cogs = cost * sold
                    profit = revenue - cogs - waste_cost
                    sold_today[ki, t] = sold
                    rows.append(dict(
                        **base_row,
                        discount_rate=disc, price=price, action_index=action,
                        action_valid=1, action_prob=float(prob), heuristic_action=nearest,
                        demand_realized=demand, units_sold=sold, ending_inventory=ending,
                        waste_units=waste, revenue=round(revenue, 2), cogs=round(cogs, 2),
                        waste_cost=round(waste_cost, 2), profit=round(profit, 2),
                        stockout_flag=int(available > 0 and ending == 0),
                        censored_flag=int(demand > available),
                        daily_shock=round(shock, 4),
                    ))
                    inventory = ending

            hist_sum[si] += sold_today
            hist_cnt[si] += 1

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "store_id", "sku_id", "slot_id"]).reset_index(drop=True)
    meta = {
        "exploration_rate": float(behavior_epsilon),
        "seed": int(seed),
        "policy_version": POLICY_VERSION,
        "behavior_policy": {
            "rule": "heuristic: raw_d = clip(1 - 0.55*util - 0.12*pt, 0.4, 1.0); nearest feasible",
            "expected_rest": "base * store_f * dow_factor * season_factor * weather_factor * sum(slot_share[t:])  (no daily_shock)",
            "urgency_threshold": 0.30, "urgency_weight": 0.55, "pressure_weight": 0.12,
            "exploration": "epsilon-uniform over feasible actions on u_explore < epsilon",
            "epsilon": float(behavior_epsilon),
        },
        "dgp": {
            "dates": [str(dates[0].date()), str(dates[-1].date())],
            "n_days": int(n_days), "split_days": {"train": TRAIN_DAYS, "val": VAL_DAYS, "test": TEST_DAYS},
            "stores": [s[0] for s in STORES], "skus": sku_ids,
            "discount_grid": DISCOUNTS.tolist(), "margin_floor": MARGIN_MIN,
            "daily_shock_sigma": DAILY_SHOCK_SIGMA, "production_noise_sigma": PROD_NOISE_SIGMA,
            "nb_dispersion": NB_DISPERSION,
            "rng": "SeedSequence(seed).spawn(3): env / demand / behavior; demand and policy uniforms pre-generated",
        },
        "n_rows": int(len(df)),
        "n_valid_rows": int(df["action_valid"].sum()),
    }
    return df, meta


def summarize_log(df: pd.DataFrame) -> dict:
    """Support diagnostics saved with every log."""
    from .policies import feasible_list, mask_to_list

    valid = df[df["action_valid"] == 1]
    trad = df[(df["split"] != "test")]
    vtrain = trad[trad["action_valid"] == 1]
    dist = valid["discount_rate"].value_counts(normalize=True).sort_index().round(4).to_dict()
    # action coverage over (sku, slot, feasible action) on fitting days (train+val)
    possible, observed = 0, 0
    for sku, g in vtrain.groupby("sku_id"):
        lp = float(g["list_price"].iloc[0])
        ct = float(g["unit_cost"].iloc[0])
        feas = feasible_list(lp, ct)
        seen = set(zip(g["slot_id"].astype(int), g["action_index"].astype(int)))
        for slot in range(1, len(SLOTS) + 1):
            for j in feas:
                possible += 1
                if (slot, j) in seen:
                    observed += 1
    return {
        "discount_distribution_valid": {str(k): float(v) for k, v in dist.items()},
        "action_coverage_trainval": observed / possible if possible else float("nan"),
        "coverage_cells_possible_trainval": possible,
        "coverage_cells_observed_trainval": observed,
        "n_valid_trainval": int(len(vtrain)),
        "n_valid_test": int((valid["split"] == "test").sum()),
    }


def dump_log(epsilon: float, seed: int, data_dir: Path = DATA_DIR, write: bool = True) -> Tuple[pd.DataFrame, dict]:
    df, meta = generate_log(seed, epsilon)
    meta.update(summarize_log(df))
    if write:
        data_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(log_path(epsilon, seed, data_dir), index=False, compression="gzip")
        meta_path(epsilon, seed, data_dir).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return df, meta


def load_log(epsilon: float, seed: int, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(log_path(epsilon, seed, data_dir), parse_dates=["date"])
    return df


# ---------------------------------------------------------------------------
# Independent replay of target policies (ground-truth policy value)
# ---------------------------------------------------------------------------

def _episode_static(seed: int) -> dict:
    """Draw one independent 30-day evaluation sample (480 SKU-day episodes).

    Environment, production, demand and policy uniforms are separate streams.
    """
    ss = np.random.SeedSequence([int(seed), 7706])
    env_ss, dem_ss, act_ss = ss.spawn(3)
    rng_env = np.random.default_rng(env_ss)
    rng_dem = np.random.default_rng(dem_ss)
    rng_act = np.random.default_rng(act_ss)

    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")
    weather: List[str] = []
    w = "sunny"
    for _ in range(N_DAYS):
        weather.append(w)
        w = str(rng_env.choice(STATES, p=TRANS[w]))
    weather_f = np.array([WEATHER_F[x] for x in weather])
    eval_idx = np.arange(TRAIN_DAYS + VAL_DAYS, N_DAYS)  # last 30 days
    n_eval = len(eval_idx)
    n_stores, n_skus = len(STORES), len(SKU_TABLE)
    shocks = np.exp(rng_env.normal(0, DAILY_SHOCK_SIGMA, size=(n_stores, n_eval)))
    safety = rng_env.uniform(0.12, 0.38, size=(n_stores, n_eval, n_skus))
    prod_noise = np.exp(rng_env.normal(0, PROD_NOISE_SIGMA, size=(n_stores, n_eval, n_skus)))

    # Build episode arrays ordered by (eval day, store, sku) -> 30 x 2 x 8 = 480.
    season_eval = _season_array(dates[eval_idx])
    rec = {k: [] for k in ("date", "store_id", "sku_id", "store_f", "dow", "season", "weather_f",
                           "shock", "base", "list_price", "unit_cost", "shelf", "elasticity",
                           "inventory", "obs_mult", "window_share")}
    for d_i, day_i in enumerate(eval_idx):
        day = dates[day_i]
        dow = float(DOW[day.day_of_week])
        for si, (store_id, store_f) in enumerate(STORES):
            for ki, sku_id in enumerate(SKU_TABLE.keys()):
                info = SKU_TABLE[sku_id]
                base = info["base_daily_demand"]
                shelf = info["shelf_life_hours"]
                ws = _usable_window_share(shelf)
                qty = (base * store_f * dow * float(season_eval[d_i]) * float(weather_f[day_i])
                       * ws * (1.0 + safety[si, d_i, ki]) * prod_noise[si, d_i, ki])
                rec["date"].append(day)
                rec["store_id"].append(store_id)
                rec["sku_id"].append(sku_id)
                rec["store_f"].append(store_f)
                rec["dow"].append(dow)
                rec["season"].append(float(season_eval[d_i]))
                rec["weather_f"].append(float(weather_f[day_i]))
                rec["shock"].append(float(shocks[si, d_i]))
                rec["base"].append(base)
                rec["list_price"].append(info["list_price"])
                rec["unit_cost"].append(info["unit_cost"])
                rec["shelf"].append(shelf)
                rec["elasticity"].append(info["elasticity"])
                rec["inventory"].append(int(max(round(qty), 0)))
                rec["obs_mult"].append(store_f * dow * float(season_eval[d_i]) * float(weather_f[day_i]))
                rec["window_share"].append(ws)
    n = len(rec["date"])
    out = {k: np.array(v) for k, v in rec.items() if k != "date"}
    out["date"] = np.array([pd.Timestamp(x) for x in rec["date"]])
    out["demand_u"] = rng_dem.uniform(1e-9, 1.0 - 1e-9, size=(n, len(SLOTS)))
    out["u_explore"] = rng_act.random(size=(n, len(SLOTS)))
    out["u_choice"] = rng_act.random(size=(n, len(SLOTS)))
    out["n"] = n
    return out


def replay_policy(static: dict, policy: str, epsilon: float = TARGET_EPS) -> dict:
    """Replay one target policy on the fixed 480-episode evaluation sample."""
    from .policies import DISCOUNTS, SLOT_SHARE, feasible_matrix, rule_indices, sample_actions

    n = static["n"]
    inventory = static["inventory"].astype(float).copy()
    feasible = feasible_matrix(static["list_price"], static["unit_cost"])
    totals = dict(profit=0.0, revenue=0.0, cogs=0.0, waste_cost=0.0,
                  produced=0.0, sold=0.0, waste=0.0, valid_slots=0, stockout_slots=0)
    slot_share = SLOT_SHARE
    for t, (slot_id, sh, _) in enumerate(SLOTS):
        remain = static["shelf"] - (sh - 7)
        inv_start = inventory
        expired = np.where(remain <= 0, inv_start, 0.0)
        available = inv_start - expired
        valid = available > 0
        slot_idx = np.full(n, t, dtype=int)
        rule = rule_indices(
            policy, available=available, remain=remain, shelf=static["shelf"],
            base=static["base"], obs_mult=static["obs_mult"], slot_idx=slot_idx,
            list_price=static["list_price"], unit_cost=static["unit_cost"],
        )
        action = sample_actions(rule, feasible, epsilon, static["u_explore"][:, t], static["u_choice"][:, t])
        disc = DISCOUNTS[action]
        price = np.round(static["list_price"] * disc, 1)
        mu = (static["base"] * static["obs_mult"] * static["shock"] * slot_share[t]
              * (price / static["list_price"]) ** (-static["elasticity"])
              * (1.0 + PROMO_LIFT * (1.0 - disc)))
        mu = np.maximum(mu, 1e-6)
        p_nb = NB_DISPERSION / (NB_DISPERSION + mu)
        demand = nbinom.ppf(static["demand_u"][:, t], NB_DISPERSION, p_nb).astype(int)
        sold = np.where(valid, np.minimum(demand, available), 0).astype(float)
        ending = np.where(valid, available - sold, 0.0)
        waste = expired + np.where(valid & (t == len(SLOTS) - 1), ending, 0.0)
        revenue = np.where(valid, price * sold, 0.0)
        cogs = np.where(valid, static["unit_cost"] * sold, 0.0)
        waste_cost = static["unit_cost"] * waste
        profit = revenue - cogs - waste_cost
        totals["profit"] += float(profit.sum())
        totals["revenue"] += float(revenue.sum())
        totals["cogs"] += float(cogs.sum())
        totals["waste_cost"] += float(waste_cost.sum())
        if t == 0:
            totals["produced"] = float(inv_start.sum())
        totals["sold"] += float(sold.sum())
        totals["waste"] += float(waste.sum())
        totals["valid_slots"] += int(valid.sum())
        totals["stockout_slots"] += int((valid & (ending == 0)).sum())
        inventory = np.where(valid, ending, 0.0)
    totals["waste_rate"] = totals["waste"] / max(totals["produced"], 1.0)
    totals["stockout_rate"] = totals["stockout_slots"] / max(totals["valid_slots"], 1)
    totals["gross_margin"] = totals["profit"] / max(totals["revenue"], 1e-9)
    return totals


def ground_truth_table(policies: Sequence[str] = ("fixed_09", "time_rule", "dynamic"),
                       n_seeds: int = 200, seed_start: int = 90001) -> pd.DataFrame:
    """Monte Carlo ground truth: per-seed 30-day total profit for each policy."""
    records = []
    for s in range(n_seeds):
        seed = seed_start + s
        static = _episode_static(seed)
        for policy in policies:
            tot = replay_policy(static, policy)
            rec = {"mc_seed": seed, "policy": policy, "n_episodes": static["n"]}
            rec.update(tot)
            records.append(rec)
    return pd.DataFrame(records)
