"""Nadaraya-Watson and local-linear kernels on sku x slot blocks.

Mirrors `src2/models.py:59-92` (assignment2_review, 854ca3b) for NW: same block,
same two standardized features, same Gaussian kernel, same fallback. LL adds a
local first-order term with ridge on slopes only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RIDGE_REL = 1e-3
MIN_BLOCK = 4
MAX_COND = 1e12


def _block_key(df: pd.DataFrame) -> np.ndarray:
    return (df["sku_id"].astype(str) + "|" + df["slot_id"].astype(str)).values


class _Base:
    def __init__(self, h: float, cols: tuple[int, int]):
        self.h = float(h)
        self.cols = tuple(cols)
        self.store = {}
        self.block_mean = {}
        self.global_mean = 0.0

    def fit(self, X, y, df):
        self.global_mean = float(np.mean(y))
        z = X[:, list(self.cols)]
        y = np.asarray(y, float)
        keys = _block_key(df)
        for b in np.unique(keys):
            m = keys == b
            self.store[b] = (z[m], y[m])
            self.block_mean[b] = float(y[m].mean())
        return self

    def _weights(self, z, x, h):
        d2 = np.sum((z - x) ** 2, axis=1)
        return np.exp(-d2 / (2.0 * h * h))

    def predict(self, X, df, return_diag=True):
        zq = X[:, list(self.cols)]
        keys = _block_key(df)
        n = len(df)
        pred = np.empty(n)
        ess = np.zeros(n)
        wmax = np.zeros(n)
        fallback = np.zeros(n, dtype=int)
        for i, (b, x) in enumerate(zip(keys, zq)):
            if b not in self.store:
                pred[i] = self.global_mean
                fallback[i] = 1
                continue
            z, y = self.store[b]
            w = self._weights(z, x, self.h)
            s = w.sum()
            if s < 1e-8:
                pred[i] = self.block_mean[b]
                fallback[i] = 1
                continue
            ess[i] = s * s / np.sum(w * w)
            wmax[i] = w.max() / s
            pred[i] = self._point(z, y, x, w, s, b, fallback, i)
        pred = np.clip(pred, 0, None)
        if return_diag:
            return pred, {"ess": ess, "wmax": wmax, "fallback": fallback}
        return pred

    def _point(self, z, y, x, w, s, b, fallback, i):
        raise NotImplementedError


class KernelNW(_Base):
    def _point(self, z, y, x, w, s, b, fallback, i):
        return float(np.dot(w, y) / s)


class LocalLinear(_Base):
    def _point(self, z, y, x, w, s, b, fallback, i):
        if len(z) < MIN_BLOCK:
            fallback[i] = 1
            return self.block_mean[b]
        dz = z - x
        X = np.column_stack([np.ones(len(z)), dz[:, 0], dz[:, 1]])
        XtW = X.T * w
        A = XtW @ X
        tr = float(np.trace(A[1:, 1:]))
        A[1:, 1:] += RIDGE_REL * tr / 2.0 * np.eye(2)
        if not np.all(np.isfinite(A)) or np.linalg.matrix_rank(A) < 3 or np.linalg.cond(A) > MAX_COND:
            fallback[i] = 1
            return self.block_mean[b]
        try:
            beta = np.linalg.solve(A, XtW @ y)
        except np.linalg.LinAlgError:
            fallback[i] = 1
            return self.block_mean[b]
        if not np.isfinite(beta[0]):
            fallback[i] = 1
            return self.block_mean[b]
        return float(beta[0])


def predict_adaptive_block(X, y, df, cols, h0=0.6, k=20, mode="floor", Xq=None, dfq=None):
    """Negative control: per-point kNN-distance bandwidth for NW."""
    z = X[:, list(cols)]
    keys = _block_key(df)
    store = {b: (z[keys == b], np.asarray(y, float)[keys == b]) for b in np.unique(keys)}
    zq = z if Xq is None else Xq[:, list(cols)]
    qkeys = keys if dfq is None else _block_key(dfq)
    pred, ess, wmax = np.empty(len(zq)), np.zeros(len(zq)), np.zeros(len(zq))
    gmean = float(np.mean(y))
    for i, (b, x) in enumerate(zip(qkeys, zq)):
        if b not in store:
            pred[i] = gmean
            continue
        zb, yb = store[b]
        d2 = np.sum((zb - x) ** 2, axis=1)
        kk = min(k, len(d2))
        dk = float(np.sqrt(np.partition(d2, kk - 1)[kk - 1]))
        h = max(h0, dk) if mode == "floor" else float(np.clip(dk, 0.4, 1.5))
        w = np.exp(-d2 / (2 * h * h))
        s = w.sum()
        if s < 1e-8:
            pred[i] = float(yb.mean())
            continue
        pred[i] = float(np.dot(w, yb) / s)
        ess[i] = s * s / np.sum(w * w)
        wmax[i] = w.max() / s
    return np.clip(pred, 0, None), {"ess": ess, "wmax": wmax, "fallback": np.zeros(len(zq), dtype=int)}


def block_cv_bandwidth(X, y, df, cols, grid=(0.4, 0.6, 0.8, 1.0, 1.2, 1.5), shrink=30.0,
                       Xq=None, dfq=None):
    """Negative control: per-block LOO bandwidth, shrunk toward 0.6."""
    z = X[:, list(cols)]
    keys = _block_key(df)
    y = np.asarray(y, float)
    chosen = {}
    for b in np.unique(keys):
        m = keys == b
        zb, yb = z[m], y[m]
        d2 = ((zb[:, None, :] - zb[None, :, :]) ** 2).sum(axis=2)
        best, best_h = np.inf, 0.6
        for h in grid:
            w = np.exp(-d2 / (2 * h * h))
            np.fill_diagonal(w, 0.0)
            s = w.sum(axis=1)
            pr = np.divide(w @ yb, s, out=np.full_like(yb, yb.mean()), where=s > 1e-8)
            e = float(np.mean(np.abs(pr - yb)))
            if e < best:
                best, best_h = e, h
        n = len(yb)
        chosen[b] = (n * best_h + shrink * 0.6) / (n + shrink) if shrink else best_h
    zq = z if Xq is None else Xq[:, list(cols)]
    qkeys = keys if dfq is None else _block_key(dfq)
    pred, ess = np.empty(len(zq)), np.zeros(len(zq))
    gmean = float(y.mean())
    for i, (b, x) in enumerate(zip(qkeys, zq)):
        if b not in chosen:
            pred[i] = gmean
            continue
        zb, yb = z[keys == b], y[keys == b]
        w = np.exp(-((zb - x) ** 2).sum(axis=1) / (2 * chosen[b] ** 2))
        s = w.sum()
        pred[i] = float(np.dot(w, yb) / s) if s > 1e-8 else float(yb.mean())
        ess[i] = s * s / np.sum(w * w) if s > 1e-8 else 0.0
    return (np.clip(pred, 0, None),
            {"ess": ess, "wmax": np.zeros(len(zq)), "fallback": np.zeros(len(zq), dtype=int)},
            chosen)
