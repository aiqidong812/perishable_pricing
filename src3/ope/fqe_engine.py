"""Finite-horizon backward Fitted Q Evaluation for the 7-slot day episodes.

The day is an episodic MDP with seven decisions t = 1..7, discount factor
gamma = 1 and terminal clearance waste already included in the slot-7 reward.
For a target policy pi:

    Q_t(s, a) = E[ r_t + gamma * V_{t+1}(s') | s_t = s, a_t = a ]
    V_{t+1}(s') = sum_{a' in A(s')} pi(a' | s') Q_{t+1}(s', a')   if s' has stock
                = r_{t+1}                                         if stock is gone

The second line is analytic: when ``available <= 0`` the remaining inventory is
either zero or expires at that slot, so later rewards are zero and the value is
the current waste cost.  ``fit_fqe_backward`` regresses Q_t on the Bellman
targets backwards from slot 7 and returns the trained models and V_1(s_1).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

from .episodes import EpisodeTensors
from .features import N_SLOTS

N_ACTIONS = 7


def _expected_next_value(model, S: np.ndarray, sku: np.ndarray, probs: np.ndarray) -> np.ndarray:
    q = model.predict_all_actions(S, sku)
    return (q * probs).sum(axis=1)


def fit_fqe_backward(
    tensors: EpisodeTensors,
    policy: str,
    model_factory: Callable[[int], object],
    gamma: float = 1.0,
) -> Tuple[List[object], np.ndarray]:
    """Fit Q_7 ... Q_1 on ``tensors`` and return (models, V_1 per episode)."""
    n_ep = tensors.n_ep
    models: List[object] = [None] * N_SLOTS
    V_next = np.zeros(n_ep, dtype=float)
    probs_policy = tensors.probs[policy]

    for t in reversed(range(N_SLOTS)):
        valid_t = tensors.valid[:, t]
        y = tensors.reward[:, t].copy()
        if t < N_SLOTS - 1:
            y = y + gamma * V_next
        model = model_factory(t)
        if valid_t.any():
            model.fit(
                tensors.S[valid_t, t], tensors.sku[valid_t],
                tensors.action[valid_t, t], y[valid_t],
            )
        models[t] = model
        # Value at slot t for every episode (used as continuation for t-1).
        V_curr = tensors.reward[:, t].copy()
        if valid_t.any():
            V_curr[valid_t] = _expected_next_value(
                model, tensors.S[valid_t, t], tensors.sku[valid_t], probs_policy[valid_t, t]
            )
        V_next = V_curr
    return models, V_next


def evaluate_fqe(
    tensors: EpisodeTensors,
    policy: str,
    models: List[object],
    gamma: float = 1.0,
) -> np.ndarray:
    """Per-episode V_1(s_1) under fixed fitted models (no refitting)."""
    n_ep = tensors.n_ep
    V_next = np.zeros(n_ep, dtype=float)
    probs_policy = tensors.probs[policy]
    for t in reversed(range(N_SLOTS)):
        valid_t = tensors.valid[:, t]
        V_curr = tensors.reward[:, t].copy()
        if valid_t.any():
            V_curr[valid_t] = _expected_next_value(
                models[t], tensors.S[valid_t, t], tensors.sku[valid_t], probs_policy[valid_t, t]
            )
        V_next = V_curr
    return V_next


def validation_bellman_mse(
    train_tensors: EpisodeTensors,
    val_tensors: EpisodeTensors,
    policy: str,
    model_factory: Callable[[int], object],
    gamma: float = 1.0,
) -> Tuple[float, List[object]]:
    """Fit on train, score the one-step Bellman target MSE on validation."""
    models, _ = fit_fqe_backward(train_tensors, policy, model_factory, gamma=gamma)
    n_ep = val_tensors.n_ep
    probs_policy = val_tensors.probs[policy]
    V_next = np.zeros(n_ep, dtype=float)
    sq_sum, count = 0.0, 0
    for t in reversed(range(N_SLOTS)):
        valid_t = val_tensors.valid[:, t]
        q_all = None
        if valid_t.any():
            S_v = val_tensors.S[valid_t, t]
            sku_v = val_tensors.sku[valid_t]
            q_all = models[t].predict_all_actions(S_v, sku_v)
            q_logged = q_all[np.arange(len(S_v)), val_tensors.action[valid_t, t]]
            y = val_tensors.reward[valid_t, t].copy()
            if t < N_SLOTS - 1:
                y = y + gamma * V_next[valid_t]
            sq_sum += float(((q_logged - y) ** 2).sum())
            count += int(valid_t.sum())
        V_curr = val_tensors.reward[:, t].copy()
        if valid_t.any():
            V_curr[valid_t] = (q_all * probs_policy[valid_t, t]).sum(axis=1)
        V_next = V_curr
    return sq_sum / max(count, 1), models
