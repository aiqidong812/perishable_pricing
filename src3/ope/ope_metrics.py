"""Off-policy evaluation baselines (IPS / SNIPS) and shared metrics.

Episode unit: one (date, store_id, sku_id) 7-slot trajectory.  For a target
policy pi and logging policy mu the trajectory weight is

    w_i = prod_{t: action_valid} pi(a_t | s_t) / mu(a_t | s_t)

with mu(a_t|s_t) the exact behaviour probability stored in the log.  No weight
clipping is applied (the prompt asks to report clipping if used); support
limitations are reported through ESS and weight quantiles instead.

Estimates refer to the total profit of the N test episodes (480 per log):
IPS   = sum_i w_i G_i
SNIPS = N * sum_i w_i G_i / sum_i w_i
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .features import N_SLOTS
from .policies import (
    TARGET_EPS,
    action_prob_at,
    feasible_matrix,
    rule_indices,
    row_policy_inputs,
)


def importance_episode_table(
    d: pd.DataFrame, policy: str, target_eps: float = TARGET_EPS
) -> Dict[str, np.ndarray]:
    """Per-episode importance weights and returns for one target policy.

    ``d`` must already contain state features (``add_state_features``) and be
    sorted on (date, store_id, sku_id, slot_id) with complete 7-slot episodes.
    """
    n = len(d)
    if n % N_SLOTS != 0:
        raise ValueError("row count is not a multiple of 7")
    n_ep = n // N_SLOTS
    inp = row_policy_inputs(d)
    feas = feasible_matrix(inp["list_price"], inp["unit_cost"])
    rule = rule_indices(policy, **inp)
    valid = d["action_valid"].to_numpy(int) == 1
    action = d["action_index"].to_numpy(int)
    tp = action_prob_at(rule[valid], action[valid], feas[valid], target_eps)
    bp = d["action_prob"].to_numpy(float)[valid]
    if np.any(bp <= 0) or np.any(tp <= 0):
        raise ValueError("non-positive behavior or target probability")
    ratio = np.ones(n, dtype=float)
    ratio[valid] = tp / bp
    w = ratio.reshape(n_ep, N_SLOTS).prod(axis=1)
    G = d["profit"].to_numpy(float).reshape(n_ep, N_SLOTS).sum(axis=1)
    dates = pd.to_datetime(d["date"]).to_numpy().reshape(n_ep, N_SLOTS)[:, 0]
    n_valid = valid.astype(int).reshape(n_ep, N_SLOTS).sum(axis=1)
    return {"w": w, "G": G, "dates": dates, "n_valid": n_valid}


def ips_snips_points(w: np.ndarray, G: np.ndarray) -> Dict[str, float]:
    n = len(w)
    sum_w = float(np.sum(w))
    sum_wg = float(np.sum(w * G))
    ess = float(sum_w ** 2 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else 0.0
    return {
        "ips": sum_wg,
        "snips": float(n * sum_wg / sum_w) if sum_w > 0 else float("nan"),
        "sum_w": sum_w,
        "ess": ess,
        "ess_frac": ess / n if n else float("nan"),
        "max_w": float(np.max(w)),
        "median_w": float(np.median(w)),
        "p95_w": float(np.quantile(w, 0.95)),
        "frac_w_gt_10": float(np.mean(w > 10.0)),
        "frac_w_gt_100": float(np.mean(w > 100.0)),
    }


def _date_index(dates: np.ndarray) -> Tuple[np.ndarray, list]:
    uniq, inv = np.unique(dates, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    return uniq, groups


def bootstrap_total_days(
    dates: np.ndarray, values: np.ndarray, n_boot: int = 500, seed: int = 0
) -> np.ndarray:
    """Day-cluster bootstrap of a sum over episodes (FQE values or IPS terms)."""
    uniq, groups = _date_index(dates)
    sums = np.array([values[g].sum() for g in groups], dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    return sums[picks].sum(axis=1)


def bootstrap_snips_days(
    dates: np.ndarray, w: np.ndarray, G: np.ndarray, n_boot: int = 500, seed: int = 0
) -> np.ndarray:
    """Day-cluster bootstrap of the SNIPS total (N fixed at the original count)."""
    uniq, groups = _date_index(dates)
    n = len(w)
    num_d = np.array([(w[g] * G[g]).sum() for g in groups], dtype=float)
    den_d = np.array([w[g].sum() for g in groups], dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    num = num_d[picks].sum(axis=1)
    den = den_d[picks].sum(axis=1)
    return n * num / np.maximum(den, 1e-300)


def bootstrap_summary(point: float, boot: np.ndarray) -> Dict[str, float]:
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "estimate": float(point),
        "boot_mean": float(boot.mean()),
        "boot_se": float(boot.std(ddof=1)),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def error_metrics(estimates: np.ndarray, true_value: float) -> Dict[str, float]:
    """Bias / MAE / RMSE / variance across independent Monte Carlo log seeds."""
    e = np.asarray(estimates, float)
    err = e - true_value
    return {
        "n_seeds": int(len(e)),
        "mean_estimate": float(e.mean()),
        "true_value": float(true_value),
        "bias": float(err.mean()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "variance": float(e.var(ddof=1)) if len(e) > 1 else float("nan"),
        "sd": float(e.std(ddof=1)) if len(e) > 1 else float("nan"),
        "relative_bias": float(err.mean() / true_value) if abs(true_value) > 1e-9 else float("nan"),
    }
