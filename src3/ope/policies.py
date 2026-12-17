"""Shared constants and policy definitions for the OPE study.

Policies
--------
* ``behavior``: the documented heuristic of ``scripts/05_simulate.py`` with an
  epsilon-mixture over the feasible discount grid.  The only change relative to
  the original generator is that ``expected_rest`` uses observable business
  environment variables (store, weekday, season, weather) and **never** the
  same-day demand shock ``daily_shock``.
* ``fixed_09``, ``time_rule``, ``dynamic``: the three target policies reused
  from Phase 2 (``src3/ope_validation/replay.py``).  They are epsilon-soft with
  ``TARGET_EPS`` so that the target distribution has full support on feasible
  actions; the ``dynamic`` rule uses the same observable ``expected_rest`` as
  the behavior rule, so its definition does not depend on the logging data.

Every policy is a mixture over the *feasible* action set
``A(s) = {j : round(list_price * DISCOUNTS[j], 1) >= cost * (1 + MARGIN_MIN)}``:
``pi(a|s) = (1 - eps) * 1[a == rule(s)] + eps / |A(s)|`` for ``a in A(s)``.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

DISCOUNTS = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
N_ACTIONS = len(DISCOUNTS)

# Two-hour slots: opening 07:00-21:00 (same as scripts/05_simulate.py).
SLOTS: Tuple[Tuple[int, int, int], ...] = (
    (1, 7, 9), (2, 9, 11), (3, 11, 13), (4, 13, 15),
    (5, 15, 17), (6, 17, 19), (7, 19, 21),
)
RAW_SLOT = np.array([0.177, 0.339, 0.337, 0.025, 0.034, 0.083, 0.004])
SLOT_SHARE = 0.5 * RAW_SLOT + 0.5 * (1.0 / len(RAW_SLOT))
SLOT_SHARE = SLOT_SHARE / SLOT_SHARE.sum()

RAW_DOW = np.array([0.931, 0.826, 0.616, 0.875, 0.938, 1.197, 1.624])  # Mon..Sun
DOW = np.clip(RAW_DOW, 0.85, 1.45)
DOW = DOW * (7.0 / DOW.sum())

ANCHOR_MONTH = np.array([3, 4, 5, 6, 7, 8], dtype=float)
ANCHOR_FACTOR = np.array([1.02, 1.03, 1.00, 0.97, 0.93, 0.92])

STORES = (("S1", 1.00), ("S2", 0.87))
STORE_F = {"S1": 1.00, "S2": 0.87}

# id, name, category, list price, cost ratio, shelf life (h), base daily demand, elasticity
SKUS = (
    ("BAG", "法棍", "面包", 8.0, 0.34, 12, 55, 1.60),
    ("CRO", "可颂", "酥点", 7.0, 0.32, 24, 42, 1.90),
    ("TOA", "吐司", "面包", 15.0, 0.37, 48, 26, 1.60),
    ("SOU", "欧包", "面包", 22.0, 0.36, 48, 18, 1.75),
    ("DAN", "丹麦", "酥点", 9.0, 0.33, 24, 30, 1.90),
    ("BGL", "贝果", "面包", 6.0, 0.30, 24, 34, 1.60),
    ("SAN", "三明治", "三明治", 12.0, 0.42, 8, 38, 2.20),
    ("CAK", "蛋糕切块", "蛋糕", 18.0, 0.35, 36, 22, 1.50),
)
SKU_IDS = tuple(s[0] for s in SKUS)
SKU_TABLE: Dict[str, dict] = {
    s[0]: dict(
        sku_id=s[0], name=s[1], category=s[2], list_price=float(s[3]),
        cost_ratio=float(s[4]), unit_cost=round(float(s[3]) * float(s[4]), 2),
        shelf_life_hours=float(s[5]), base_daily_demand=float(s[6]), elasticity=float(s[7]),
    )
    for s in SKUS
}

WEATHER_F = {"sunny": 1.02, "cloudy": 0.97, "rainy": 0.86}
STATES = ["sunny", "cloudy", "rainy"]
TRANS = {
    "sunny": [0.62, 0.28, 0.10],
    "cloudy": [0.35, 0.45, 0.20],
    "rainy": [0.25, 0.45, 0.30],
}

MARGIN_MIN = 0.15
NB_DISPERSION = 12.0
DAILY_SHOCK_SIGMA = 0.10
PROD_NOISE_SIGMA = 0.18
PROMO_LIFT = 0.12

# Exploration rates of the logging policy (adjustment prompt section 5.2).
EXPLORATION_RATES = (0.15, 0.30, 0.50)
# Target policies are epsilon-soft, same convention as Phase 2 replay.
TARGET_EPS = 0.10
BEHAVIOR_URGENCY_THRESHOLD = 0.30
BEHAVIOR_URGENCY_WEIGHT = 0.55
BEHAVIOR_PRESSURE_WEIGHT = 0.12
TARGET_POLICIES = ("fixed_09", "time_rule", "dynamic")
POLICY_VERSION = "ope-v1: behavior=fixed-expected-rest(no daily_shock); targets=fixed_09/time_rule/dynamic eps=0.10"


def season_factor(date) -> float:
    ts = pd.Timestamp(date)
    mf = ts.month + (ts.day - 1) / ts.days_in_month
    return float(np.interp(mf, ANCHOR_MONTH, ANCHOR_FACTOR))


def season_factors(dates) -> np.ndarray:
    return np.array([season_factor(d) for d in pd.to_datetime(dates)], dtype=float)


def feasible_list(list_price: float, cost: float, margin: float = MARGIN_MIN) -> Tuple[int, ...]:
    """Indices of feasible discount levels for a SKU."""
    return tuple(
        j for j in range(N_ACTIONS)
        if round(list_price * DISCOUNTS[j], 1) >= cost * (1.0 + margin) - 1e-12
    )


def feasible_matrix(list_price: np.ndarray, cost: np.ndarray,
                    margin: float = MARGIN_MIN) -> np.ndarray:
    """Boolean (n, 7) feasibility mask, vectorised over rows."""
    lp = np.asarray(list_price, dtype=float)[:, None]
    ct = np.asarray(cost, dtype=float)[:, None]
    prices = np.round(lp * DISCOUNTS[None, :], 1)
    return prices >= ct * (1.0 + margin) - 1e-12


def feasible_mask_int(mask_row: np.ndarray) -> int:
    out = 0
    for j, v in enumerate(mask_row):
        if v:
            out |= (1 << j)
    return int(out)


def mask_from_int(value: int, n: int = N_ACTIONS) -> np.ndarray:
    return np.array([(int(value) >> j) & 1 for j in range(n)], dtype=bool)


def mask_to_list(value: int, n: int = N_ACTIONS) -> list:
    return [j for j in range(n) if (int(value) >> j) & 1]


def _grid_min_abs(target: np.ndarray, feasible: np.ndarray) -> np.ndarray:
    """Index of the feasible discount closest to ``target`` (ties -> smaller j)."""
    diff = np.abs(DISCOUNTS[None, :] - target[:, None])
    diff = np.where(feasible, diff, np.inf)
    return np.argmin(diff, axis=1)


def observable_day_mult(store_f, dow, season, weather_factor):
    """Multiplicative day factor observable at pricing time (no daily_shock)."""
    return np.asarray(store_f, float) * np.asarray(dow, float) * np.asarray(season, float) * np.asarray(weather_factor, float)


def expected_rest_observable(base, obs_mult, slot_idx: np.ndarray) -> np.ndarray:
    """Expected demand over the remaining slots from observable information."""
    tail = np.array([SLOT_SHARE[int(t):].sum() for t in range(len(SLOT_SHARE))])
    return np.asarray(base, float) * np.asarray(obs_mult, float) * tail[np.asarray(slot_idx, int)]


def rule_indices(
    policy: str,
    *,
    available: np.ndarray,
    remain: np.ndarray,
    shelf: np.ndarray,
    base: np.ndarray,
    obs_mult: np.ndarray,
    slot_idx: np.ndarray,
    list_price: np.ndarray,
    unit_cost: np.ndarray,
) -> np.ndarray:
    """Deterministic rule action index for each row (vectorised)."""
    available = np.asarray(available, float)
    remain = np.asarray(remain, float)
    shelf = np.asarray(shelf, float)
    feasible = feasible_matrix(list_price, unit_cost)
    urgency = 1.0 - np.maximum(remain, 0.0) / shelf
    if policy == "behavior":
        util = np.clip((urgency - 0.30) / 0.70, 0.0, 1.0)
        pressure = available / np.maximum(expected_rest_observable(base, obs_mult, slot_idx), 1.0)
        pt = np.clip(np.log(np.maximum(pressure, 1e-9)), 0.0, 1.5) / 1.5
        target = 1.0 - BEHAVIOR_URGENCY_WEIGHT * util - BEHAVIOR_PRESSURE_WEIGHT * pt
        target = np.clip(target, 0.4, 1.0)
    elif policy == "fixed_09":
        target = np.full_like(available, 0.9)
    elif policy == "time_rule":
        grid = np.array([1.0, 1.0, 0.95, 0.9, 0.8, 0.7, 0.6])
        target = grid[np.asarray(slot_idx, int)]
    elif policy == "dynamic":
        util = np.clip((urgency - 0.25) / 0.75, 0.0, 1.0)
        pressure = available / np.maximum(expected_rest_observable(base, obs_mult, slot_idx), 1.0)
        pt = np.clip(np.log(np.maximum(pressure, 1e-9)), 0.0, 1.5) / 1.5
        target = np.clip(1.0 - 0.50 * util - 0.28 * pt, 0.4, 1.0)
    else:
        raise ValueError(f"unknown policy: {policy}")
    return _grid_min_abs(np.asarray(target, float), feasible)


def action_prob_matrix(rule_idx: np.ndarray, feasible: np.ndarray, epsilon: float) -> np.ndarray:
    """(n, 7) probabilities of the epsilon-soft policy around ``rule_idx``."""
    rule_idx = np.asarray(rule_idx, int)
    feasible = np.asarray(feasible, bool)
    n = len(rule_idx)
    counts = feasible.sum(axis=1).astype(float)
    probs = np.zeros((n, N_ACTIONS), dtype=float)
    probs[feasible] = (epsilon / counts[:, None] * np.ones((1, N_ACTIONS)))[feasible]
    probs[np.arange(n), rule_idx] += 1.0 - epsilon
    return probs


def action_prob_at(rule_idx: np.ndarray, action_idx: np.ndarray, feasible: np.ndarray,
                   epsilon: float) -> np.ndarray:
    """Probability of the logged action under an epsilon-soft policy."""
    rule_idx = np.asarray(rule_idx, int)
    action_idx = np.asarray(action_idx, int)
    counts = feasible.sum(axis=1).astype(float)
    prob = epsilon / counts
    prob = prob + (1.0 - epsilon) * (action_idx == rule_idx).astype(float)
    return prob


def sample_actions(rule_idx: np.ndarray, feasible: np.ndarray, epsilon: float,
                   u_explore: np.ndarray, u_choice: np.ndarray) -> np.ndarray:
    """Sample actions with common random numbers (nested in epsilon).

    If ``u_explore < epsilon`` an action is drawn uniformly from the feasible set
    via ``u_choice``; otherwise the rule action is taken.  Increasing epsilon on
    the same underlying uniforms only turns more rows into exploration draws, so
    logs at different exploration rates share a common-random-number coupling.
    """
    rule_idx = np.asarray(rule_idx, int)
    feasible = np.asarray(feasible, bool)
    n = len(rule_idx)
    out = rule_idx.copy()
    explore = np.asarray(u_explore, float) < epsilon
    counts = feasible.sum(axis=1)
    choice_slot = np.minimum((np.asarray(u_choice, float) * counts).astype(int), counts - 1)
    for i in np.flatnonzero(explore):
        feas = np.flatnonzero(feasible[i])
        out[i] = feas[choice_slot[i]]
    return out


def row_policy_inputs(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Assemble the fields required by :func:`rule_indices` from a log frame."""
    dates = pd.to_datetime(df["date"])
    slot_idx = df["slot_id"].to_numpy(int) - 1
    base = df["sku_id"].map({k: v["base_daily_demand"] for k, v in SKU_TABLE.items()}).to_numpy(float)
    shelf = df["shelf_life_hours"].to_numpy(float)
    store_f = df["store_id"].map(STORE_F).to_numpy(float)
    dow = DOW[df["weekday"].to_numpy(int) - 1]
    season = season_factors(dates)
    wf = df["weather"].map(WEATHER_F).to_numpy(float)
    obs_mult = observable_day_mult(store_f, dow, season, wf)
    return dict(
        available=df["inventory_start"].to_numpy(float) - df["expired_units"].to_numpy(float),
        remain=df["shelf_life_remaining_h"].to_numpy(float),
        shelf=shelf,
        base=base,
        obs_mult=obs_mult,
        slot_idx=slot_idx,
        list_price=df["list_price"].to_numpy(float),
        unit_cost=df["unit_cost"].to_numpy(float),
    )


def policy_probs_for_rows(df: pd.DataFrame, policy: str, epsilon: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rule_idx, feasible mask, (n, 7) probability matrix) for rows of ``df``."""
    inp = row_policy_inputs(df)
    feasible = feasible_matrix(inp["list_price"], inp["unit_cost"])
    rule = rule_indices(policy, **inp)
    probs = action_prob_matrix(rule, feasible, epsilon)
    return rule, feasible, probs
