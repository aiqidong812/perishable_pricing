"""Linear Fitted Q Evaluation baseline.

Same state variables, action set, reward, episode structure, termination and
backward Bellman targets as Kernel FQE; only the value-function class changes
from an RKHS to a linear model in an explicit feature map:

    Q(s, a) = phi(s, a)^T w
    phi(s, a) = [1, s, onehot(sku), onehot(a), onehot(a) x s_inter]

where ``s`` are the same standardized numeric state features used by the
kernel, ``s_inter`` is a fixed subset of inventory/forecast state variables, and
the action interaction block lets the slope in inventory depend on the discount.
Ridge regression minimizes ``sum_i (y_i - phi_i^T w)^2 + lambda ||w||^2`` with
the intercept unpenalized; ``lambda = lam_rel * n_rows`` makes the grid
comparable across sample sizes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .features import STATE_FEATURES, N_SKUS
from .policies import N_ACTIONS

INTERACTION_FEATURES: Tuple[str, ...] = (
    "log_available",
    "urgency",
    "log_forecast_rest",
    "log_inv_pressure",
    "log_sku_cum_ratio",
    "obs_mult",
)
_INTER_IDX = np.array([STATE_FEATURES.index(f) for f in INTERACTION_FEATURES], dtype=int)


@dataclass(frozen=True)
class LinearConfig:
    lam_rel: float = 1e-3


class RidgeLinearQ:
    def __init__(self, cfg: LinearConfig):
        self.cfg = cfg
        self.w = None
        self.inter_idx = _INTER_IDX

    def _design(self, S: np.ndarray, sku: np.ndarray, a: np.ndarray) -> np.ndarray:
        n = len(S)
        sku_oh = np.zeros((n, N_SKUS))
        sku_oh[np.arange(n), sku] = 1.0
        act_oh = np.zeros((n, N_ACTIONS))
        act_oh[np.arange(n), a] = 1.0
        s_inter = S[:, self.inter_idx]
        inter = (act_oh[:, :, None] * s_inter[:, None, :]).reshape(n, N_ACTIONS * len(self.inter_idx))
        return np.hstack([np.ones((n, 1)), S, sku_oh, act_oh, inter])

    def fit(self, S: np.ndarray, sku: np.ndarray, a: np.ndarray, y: np.ndarray) -> "RidgeLinearQ":
        S = np.asarray(S, float)
        sku = np.asarray(sku, int)
        a = np.asarray(a, int)
        y = np.asarray(y, float)
        phi = self._design(S, sku, a)
        n, p = phi.shape
        lam = self.cfg.lam_rel * n
        A = phi.T @ phi
        pen = np.full(p, lam)
        pen[0] = 0.0
        A[np.diag_indices(p)] += pen
        self.w = np.linalg.solve(A, phi.T @ y)
        return self

    def predict_all_actions(self, S: np.ndarray, sku: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("model is not fitted")
        S = np.asarray(S, float)
        sku = np.asarray(sku, int)
        n = len(S)
        d = S.shape[1]
        sku_oh = np.zeros((n, N_SKUS))
        sku_oh[np.arange(n), sku] = 1.0
        w = self.w
        base = w[0] + S @ w[1:1 + d] + sku_oh @ w[1 + d:1 + d + N_SKUS]
        off = 1 + d + N_SKUS
        w_act = w[off:off + N_ACTIONS]
        w_inter = w[off + N_ACTIONS:].reshape(N_ACTIONS, len(self.inter_idx))
        s_inter = S[:, self.inter_idx]
        out = np.empty((n, N_ACTIONS))
        for a in range(N_ACTIONS):
            out[:, a] = base + w_act[a] + s_inter @ w_inter[a]
        return out

    def predict_logged(self, S: np.ndarray, sku: np.ndarray, a: np.ndarray) -> np.ndarray:
        q = self.predict_all_actions(S, sku)
        return q[np.arange(len(q)), np.asarray(a, int)]


def linear_model_factory(cfg: LinearConfig):
    def factory(slot: int) -> RidgeLinearQ:
        return RidgeLinearQ(cfg)
    return factory
