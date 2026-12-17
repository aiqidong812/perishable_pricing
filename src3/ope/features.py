"""Observable state features for off-policy evaluation.

All features are computed from fields that a store observes at pricing time
(previous days' sales, today's earlier slots, inventory, shelf life, calendar
and weather).  ``daily_shock`` is *never* used as a feature; it stays in the log
only as an audit column of the data-generating process.

Each (date, store_id, sku_id) block is one 7-slot episode.  The within-episode
"belief" features (cumulative sales ratio, remaining forecast) use only slots
strictly earlier than the current one, so they are available when the price of
the current slot is set.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from .policies import DOW, SKU_IDS, SKU_TABLE, SLOT_SHARE, STORE_F, WEATHER_F, season_factors

EPISODE_KEYS = ["date", "store_id", "sku_id"]
N_SLOTS = len(SLOT_SHARE)
N_SKUS = len(SKU_IDS)
N_STORES = 2
SKU_CODE = {s: i for i, s in enumerate(SKU_IDS)}

# Raw numeric state variables (after add_state_features).
STATE_FEATURES: Tuple[str, ...] = (
    "log_available",
    "shelf_life_remaining_h",
    "urgency",
    "log_forecast",
    "log_forecast_rest",
    "log_inv_pressure",
    "log_sku_cum_ratio",
    "log_store_cum_ratio",
    "obs_mult",
    "base_daily_demand",
    "list_price",
    "unit_cost",
    "temperature_c",
)


def add_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy of ``df`` with observable state features added.

    The function expects the complete store x SKU x day x slot grid produced by
    :mod:`src3.ope.simulator` (every episode has all seven slots).
    """
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["date", "store_id", "sku_id", "slot_id"]).reset_index(drop=True)
    n = len(d)
    if n % N_SLOTS != 0:
        raise ValueError("log is not a complete 7-slot grid")
    n_ep = n // N_SLOTS
    # Every episode must cover slots 1..7 in order.
    if not np.array_equal(d["slot_id"].to_numpy(int), np.tile(np.arange(1, N_SLOTS + 1), n_ep)):
        raise ValueError("log rows are not aligned on 7-slot episodes")

    d["base_daily_demand"] = d["sku_id"].map(
        {k: v["base_daily_demand"] for k, v in SKU_TABLE.items()}
    ).astype(float)
    d["store_factor"] = d["store_id"].map(STORE_F).astype(float)
    d["dow_factor"] = DOW[d["weekday"].to_numpy(int) - 1]
    d["season_factor"] = season_factors(d["date"])
    d["weather_factor"] = d["weather"].map(WEATHER_F).astype(float)
    d["obs_mult"] = d["store_factor"] * d["dow_factor"] * d["season_factor"] * d["weather_factor"]
    d["available"] = d["inventory_start"] - d["expired_units"]
    d["urgency"] = 1.0 - d["shelf_life_remaining_h"].clip(lower=0) / d["shelf_life_hours"]
    tail = np.array([SLOT_SHARE[t:].sum() for t in range(N_SLOTS)])
    slot_idx = d["slot_id"].to_numpy(int) - 1
    d["expected_rest"] = d["base_daily_demand"] * d["obs_mult"] * tail[slot_idx]

    # ---- within-episode features (episode-major reshape) ----
    sold = d["units_sold"].to_numpy(float).reshape(n_ep, N_SLOTS)
    fc = d["demand_forecast"].to_numpy(float).reshape(n_ep, N_SLOTS)
    cum_sold_before = np.cumsum(sold, axis=1) - sold
    cum_fc_before = np.cumsum(fc, axis=1) - fc
    forecast_rest = np.cumsum(fc[:, ::-1], axis=1)[:, ::-1]
    d["cum_sold_before"] = cum_sold_before.ravel()
    d["cum_fc_before"] = cum_fc_before.ravel()
    d["sku_cum_ratio"] = ((cum_sold_before + 1.0) / (cum_fc_before + 1.0)).ravel()
    d["forecast_rest"] = forecast_rest.ravel()
    d["inv_pressure"] = d["available"].to_numpy(float) / np.maximum(d["forecast_rest"].to_numpy(float), 1.0)

    # ---- store-day belief across all SKUs, earlier slots only ----
    n_store_days = n // (N_SKUS * N_SLOTS)
    sold_ss = sold.reshape(n_store_days, N_SKUS, N_SLOTS).sum(axis=1)
    fc_ss = fc.reshape(n_store_days, N_SKUS, N_SLOTS).sum(axis=1)
    ss_sold_before = np.cumsum(sold_ss, axis=1) - sold_ss
    ss_fc_before = np.cumsum(fc_ss, axis=1) - fc_ss
    ss_ratio = (ss_sold_before + 1.0) / (ss_fc_before + 1.0)  # (n_store_days, 7)
    d["store_cum_ratio"] = np.tile(ss_ratio, (1, N_SKUS)).reshape(-1)

    d["log_available"] = np.log1p(d["available"].clip(lower=0))
    d["log_inventory_start"] = np.log1p(d["inventory_start"].clip(lower=0))
    d["log_forecast"] = np.log1p(d["demand_forecast"].clip(lower=0))
    d["log_forecast_rest"] = np.log1p(d["forecast_rest"].clip(lower=0))
    d["log_inv_pressure"] = np.log1p(d["inv_pressure"].clip(lower=0))
    d["log_expected_rest"] = np.log1p(d["expected_rest"].clip(lower=0))
    d["log_sku_cum_ratio"] = np.log(d["sku_cum_ratio"].clip(lower=1e-6))
    d["log_store_cum_ratio"] = np.log(d["store_cum_ratio"].clip(lower=1e-6))
    d["sku_code"] = d["sku_id"].map(SKU_CODE).astype(int)
    return d


def state_array(d: pd.DataFrame, features: Sequence[str] = STATE_FEATURES,
                scaler: Tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Numeric state matrix (n, d); optionally standardized with a fitted scaler."""
    x = d[list(features)].to_numpy(dtype=float)
    if scaler is not None:
        mean, std = scaler
        x = (x - mean) / std
    return x


def fit_scaler(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean/std from the training rows only."""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std > 1e-9, std, 1.0)
    return mean, std


def summarize_episodes(d: pd.DataFrame) -> Dict[str, float]:
    """Small sanity summary used in the feasibility report."""
    per_episode = d.groupby(EPISODE_KEYS, sort=False).agg(
        n_slots=("slot_id", "size"), n_valid=("action_valid", "sum"),
        profit=("profit", "sum"),
    )
    return {
        "n_rows": int(len(d)),
        "n_episodes": int(len(per_episode)),
        "slots_per_episode_min": int(per_episode["n_slots"].min()),
        "slots_per_episode_max": int(per_episode["n_slots"].max()),
        "episodes_no_valid_slot": int((per_episode["n_valid"] == 0).sum()),
        "mean_valid_slots": float(per_episode["n_valid"].mean()),
        "mean_episode_profit": float(per_episode["profit"].mean()),
    }
