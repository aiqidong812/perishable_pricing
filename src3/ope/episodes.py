"""Convert a feature-engineered 7-slot log into episode tensors for FQE.

An episode is one (date, store_id, sku_id) SKU-day trajectory with exactly
seven slots.  Every tensor is episode-major so that the backward Fitted Q
Evaluation recursion can read the next state of each row directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from .features import EPISODE_KEYS, N_SLOTS, STATE_FEATURES
from .policies import (
    N_ACTIONS,
    TARGET_EPS,
    action_prob_matrix,
    feasible_matrix,
    mask_from_int,
    rule_indices,
    row_policy_inputs,
)


@dataclass
class EpisodeTensors:
    n_ep: int
    S: np.ndarray            # (n_ep, 7, d) numeric state features (raw)
    sku: np.ndarray          # (n_ep,) int code 0..7
    action: np.ndarray       # (n_ep, 7) logged action index (-1 if invalid)
    valid: np.ndarray        # (n_ep, 7) bool, action_valid
    reward: np.ndarray       # (n_ep, 7) slot profit (CNY)
    feasible: np.ndarray     # (n_ep, 7, 7) bool
    probs: Dict[str, np.ndarray]  # policy -> (n_ep, 7, 7) epsilon-soft probs
    dates: np.ndarray        # (n_ep,) datetime64[D]
    features: Tuple[str, ...] = STATE_FEATURES

    def with_state_scaled(self, mean: np.ndarray, std: np.ndarray) -> "EpisodeTensors":
        S = (self.S - mean[None, None, :]) / std[None, None, :]
        return EpisodeTensors(
            self.n_ep, S, self.sku, self.action, self.valid, self.reward,
            self.feasible, self.probs, self.dates, self.features,
        )


def _decode_masks(mask_int: np.ndarray) -> np.ndarray:
    n = len(mask_int)
    out = np.zeros((n, N_ACTIONS), dtype=bool)
    for j in range(N_ACTIONS):
        out[:, j] = ((mask_int.astype(np.int64) >> j) & 1).astype(bool)
    return out


def build_episode_tensors(
    df: pd.DataFrame,
    policies: Sequence[str] = ("fixed_09", "time_rule", "dynamic"),
    target_eps: float = TARGET_EPS,
) -> EpisodeTensors:
    """Build episode tensors from a frame that already has state features."""
    d = df.sort_values(["date", "store_id", "sku_id", "slot_id"]).reset_index(drop=True)
    n = len(d)
    if n % N_SLOTS != 0:
        raise ValueError("row count is not a multiple of 7")
    n_ep = n // N_SLOTS
    if not np.array_equal(d["slot_id"].to_numpy(int), np.tile(np.arange(1, N_SLOTS + 1), n_ep)):
        raise ValueError("rows are not aligned on 7-slot episodes")

    S = d[list(STATE_FEATURES)].to_numpy(dtype=float).reshape(n_ep, N_SLOTS, len(STATE_FEATURES))
    sku = d["sku_code"].to_numpy(int).reshape(n_ep, N_SLOTS)[:, 0]
    action = d["action_index"].to_numpy(int).reshape(n_ep, N_SLOTS)
    valid = d["action_valid"].to_numpy(int).astype(bool).reshape(n_ep, N_SLOTS)
    reward = d["profit"].to_numpy(dtype=float).reshape(n_ep, N_SLOTS)
    feasible_rows = _decode_masks(d["feasible_mask"].to_numpy(int))
    feasible = feasible_rows.reshape(n_ep, N_SLOTS, N_ACTIONS)
    dates = pd.to_datetime(d["date"]).to_numpy().reshape(n_ep, N_SLOTS)[:, 0]

    inp = row_policy_inputs(d)
    feas_check = feasible_matrix(inp["list_price"], inp["unit_cost"])
    if not np.array_equal(feas_check, feasible_rows):
        raise ValueError("feasible_mask column disagrees with price/cost margin rule")

    probs: Dict[str, np.ndarray] = {}
    for policy in policies:
        rule = rule_indices(policy, **inp).reshape(n_ep, N_SLOTS)
        probs[policy] = action_prob_matrix(rule.ravel(), feasible_rows, target_eps).reshape(
            n_ep, N_SLOTS, N_ACTIONS
        )
    return EpisodeTensors(n_ep, S, sku, action, valid, reward, feasible, probs, dates)


def subset_episodes(t: EpisodeTensors, mask: np.ndarray) -> EpisodeTensors:
    """Select a subset of episodes (by boolean mask over n_ep)."""
    return EpisodeTensors(
        int(mask.sum()), t.S[mask], t.sku[mask], t.action[mask], t.valid[mask],
        t.reward[mask], t.feasible[mask],
        {k: v[mask] for k, v in t.probs.items()}, t.dates[mask], t.features,
    )
