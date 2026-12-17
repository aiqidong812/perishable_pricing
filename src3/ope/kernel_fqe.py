"""Kernel Ridge Regression backend for Fitted Q Evaluation.

Hypothesis space (RKHS)
-----------------------
The state-action kernel is the product of a state kernel and an action kernel:

    k((s, a), (s', a')) = k_S(s, s') * k_A(a, a')
    k_S(s, s') = exp(-1/2 * sum_j (s_j - s'_j)^2 / h_s^2) * 1[sku(s) == sku(s')]  (indicator mode)
               = exp(-1/2 * sum_j (s_j - s'_j)^2 / h_s^2)                        (numeric mode)
    k_A(a, a') = exp(-1/2 * (d_a - d_a')^2 / h_a^2)                                (gaussian)
               = 1[a == a']                                                         (indicator)

where ``s_j`` are the standardized numeric state variables and ``d_a`` is the
discount of action ``a``.  An RKHS function is ``Q(s, a) = sum_i alpha_i
k((s_i, a_i), (s, a))``.

Optimization
------------
Kernel ridge regression minimizes

    sum_i (y_i - Q(x_i))^2 + lambda ||Q||^2_H  =>  alpha = (K + lambda I)^{-1} y.

With n training rows per slot the exact solve costs O(n^3) time and O(n^2)
memory.  The default implementation uses a Nystrom approximation with m
landmarks (m << n): K ~ K_nm K_mm^{-1} K_mn, which costs O(n m^2 + m^3) and
reduces to the exact solution when m = n.  ``ExactKRR`` is kept for the
small-sample equivalence test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .policies import DISCOUNTS, N_ACTIONS


@dataclass(frozen=True)
class KernelConfig:
    h_s: float = 2.0
    action_kernel: str = "gaussian"   # "gaussian" | "indicator"
    h_a: float = 0.2
    cat_mode: str = "indicator"       # "indicator" | "numeric"
    lam: float = 0.1
    n_landmarks: int = 320
    jitter: float = 1e-8


def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    aa = np.einsum("ij,ij->i", A, A)[:, None]
    bb = np.einsum("ij,ij->i", B, B)[None, :]
    return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)


def _state_kernel_block(cfg: KernelConfig, S1: np.ndarray, sku1: np.ndarray,
                        S2: np.ndarray, sku2: np.ndarray) -> np.ndarray:
    k = np.exp(-0.5 * _sqdist(S1, S2) / (cfg.h_s ** 2))
    if cfg.cat_mode == "indicator":
        k *= (sku1[:, None] == sku2[None, :]).astype(float)
    return k


def action_kernel_vector(cfg: KernelConfig, a_target: int, a_other: np.ndarray) -> np.ndarray:
    """Kernel between one candidate action and an array of other actions."""
    a_other = np.asarray(a_other, int)
    if cfg.action_kernel == "indicator":
        return (a_other == int(a_target)).astype(float)
    if cfg.action_kernel == "gaussian":
        diff = DISCOUNTS[int(a_target)] - DISCOUNTS[a_other]
        return np.exp(-0.5 * (diff / cfg.h_a) ** 2)
    raise ValueError(cfg.action_kernel)


def _action_kernel_block(cfg: KernelConfig, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    a1 = np.asarray(a1, int)
    a2 = np.asarray(a2, int)
    if cfg.action_kernel == "indicator":
        return (a1[:, None] == a2[None, :]).astype(float)
    if cfg.action_kernel == "gaussian":
        diff = DISCOUNTS[a1][:, None] - DISCOUNTS[a2][None, :]
        return np.exp(-0.5 * (diff / cfg.h_a) ** 2)
    raise ValueError(cfg.action_kernel)


def _select_landmarks(cfg: KernelConfig, sku: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = min(cfg.n_landmarks, n)
    if cfg.n_landmarks >= n:
        return np.arange(n)
    if cfg.cat_mode == "indicator":
        skus = np.unique(sku)
        per = max(1, m // len(skus))
        parts = []
        for s in skus:
            loc = np.flatnonzero(sku == s)
            take = min(per, len(loc))
            parts.append(rng.choice(loc, size=take, replace=False))
        idx = np.concatenate(parts)
        if len(idx) > m:
            idx = rng.choice(idx, size=m, replace=False)
    else:
        idx = rng.choice(n, size=m, replace=False)
    return np.sort(idx)


def _chol_with_jitter(k: np.ndarray, jitter: float) -> np.ndarray:
    """Lower Cholesky factor, escalating jitter if needed."""
    m = k.shape[0]
    for j in (jitter, jitter * 100, jitter * 1e4, 1e-3):
        try:
            return np.linalg.cholesky(k + j * np.eye(m))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("kernel matrix is not positive definite")


class NystromKRR:
    """Nystrom kernel ridge regression with product state x action kernel."""

    def __init__(self, cfg: KernelConfig, seed: int = 0):
        self.cfg = cfg
        self.seed = int(seed)
        self.S_l: Optional[np.ndarray] = None
        self.sku_l: Optional[np.ndarray] = None
        self.a_l: Optional[np.ndarray] = None
        self.beta: Optional[np.ndarray] = None
        self.n_train = 0
        self.n_landmarks = 0

    # -- fitting -----------------------------------------------------------
    def fit(self, S: np.ndarray, sku: np.ndarray, a: np.ndarray, y: np.ndarray) -> "NystromKRR":
        S = np.asarray(S, float)
        sku = np.asarray(sku, int)
        a = np.asarray(a, int)
        y = np.asarray(y, float)
        n = len(y)
        if n == 0:
            raise ValueError("cannot fit on zero rows")
        self.n_train = n
        idx = _select_landmarks(self.cfg, sku, n, self.seed)
        self.S_l = S[idx]
        self.sku_l = sku[idx]
        self.a_l = a[idx]
        m = len(idx)
        self.n_landmarks = m

        K_mm = _state_kernel_block(self.cfg, self.S_l, self.sku_l, self.S_l, self.sku_l) \
            * _action_kernel_block(self.cfg, self.a_l, self.a_l)
        L = _chol_with_jitter(K_mm, self.cfg.jitter)

        K_nm = _state_kernel_block(self.cfg, S, sku, self.S_l, self.sku_l) \
            * _action_kernel_block(self.cfg, a, self.a_l)
        # Phi = K_nm L^{-T}
        Phi = solve_triangular(L, K_nm.T, lower=True).T
        A = Phi.T @ Phi + self.cfg.lam * np.eye(m)
        b = Phi.T @ y
        w = cho_solve(cho_factor(A, lower=True), b)
        # prediction = K_new,m L^{-T} w = K_new,m beta
        self.beta = solve_triangular(L.T, w, lower=False)
        return self

    # -- prediction --------------------------------------------------------
    def predict_all_actions(self, S: np.ndarray, sku: np.ndarray) -> np.ndarray:
        if self.beta is None:
            raise RuntimeError("model is not fitted")
        S = np.asarray(S, float)
        sku = np.asarray(sku, int)
        if len(S) == 0:
            return np.zeros((0, N_ACTIONS))
        K_S = _state_kernel_block(self.cfg, S, sku, self.S_l, self.sku_l)
        out = np.empty((len(S), N_ACTIONS), dtype=float)
        for a in range(N_ACTIONS):
            kA = action_kernel_vector(self.cfg, a, self.a_l)
            out[:, a] = (K_S * kA[None, :]) @ self.beta
        return out

    def predict_logged(self, S: np.ndarray, sku: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.beta is None:
            raise RuntimeError("model is not fitted")
        S = np.asarray(S, float)
        sku = np.asarray(sku, int)
        a = np.asarray(a, int)
        if len(S) == 0:
            return np.zeros(0)
        K_S = _state_kernel_block(self.cfg, S, sku, self.S_l, self.sku_l)
        K_A = _action_kernel_block(self.cfg, a, self.a_l)
        return ((K_S * K_A) @ self.beta)


class ExactKRR:
    """Exact KRR for small-sample correctness checks (O(n^3))."""

    def __init__(self, cfg: KernelConfig):
        self.cfg = cfg
        self.S_tr: Optional[np.ndarray] = None
        self.sku_tr: Optional[np.ndarray] = None
        self.a_tr: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None

    def fit(self, S: np.ndarray, sku: np.ndarray, a: np.ndarray, y: np.ndarray) -> "ExactKRR":
        self.S_tr = np.asarray(S, float)
        self.sku_tr = np.asarray(sku, int)
        self.a_tr = np.asarray(a, int)
        y = np.asarray(y, float)
        K = _state_kernel_block(self.cfg, self.S_tr, self.sku_tr, self.S_tr, self.sku_tr) \
            * _action_kernel_block(self.cfg, self.a_tr, self.a_tr)
        A = K + self.cfg.lam * np.eye(len(y))
        self.alpha = np.linalg.solve(A, y)
        return self

    def predict_logged(self, S: np.ndarray, sku: np.ndarray, a: np.ndarray) -> np.ndarray:
        S = np.asarray(S, float)
        sku = np.asarray(sku, int)
        a = np.asarray(a, int)
        K = _state_kernel_block(self.cfg, S, sku, self.S_tr, self.sku_tr) \
            * _action_kernel_block(self.cfg, a, self.a_tr)
        return K @ self.alpha

    def predict_all_actions(self, S: np.ndarray, sku: np.ndarray) -> np.ndarray:
        S = np.asarray(S, float)
        sku = np.asarray(sku, int)
        K_S = _state_kernel_block(self.cfg, S, sku, self.S_tr, self.sku_tr)
        out = np.empty((len(S), N_ACTIONS), dtype=float)
        for a in range(N_ACTIONS):
            kA = action_kernel_vector(self.cfg, a, self.a_tr)
            out[:, a] = (K_S * kA[None, :]) @ self.alpha
        return out


def kernel_model_factory(cfg: KernelConfig, base_seed: int = 0) -> Callable[[int], NystromKRR]:
    """Factory returning one NystromKRR per slot with a deterministic seed."""
    def factory(slot: int) -> NystromKRR:
        return NystromKRR(cfg, seed=int(base_seed) + 1009 * int(slot))
    return factory
