"""Four demand estimators with a common fit/predict interface."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor


class GlobalGBM:
    """Gradient-boosted trees (LightGBM) on the full feature matrix."""

    def __init__(self, n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42):
        from lightgbm import LGBMRegressor

        self.model = LGBMRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
            min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
            random_state=random_state, verbose=-1,
        )

    def fit(self, X, y, **kw):
        self.model.fit(X, y)
        return self

    def predict(self, X, **kw):
        return np.clip(self.model.predict(X), 0, None)


class Partition:
    """Piecewise-constant estimator: mean of y inside each cell, hierarchical fallback."""

    def __init__(self, keys):
        self.keys = keys
        self.global_mean = 0.0
        self.cell = {}
        self.parent = {}

    def fit(self, df, y):
        d = df.copy()
        d["_y"] = np.asarray(y, float)
        self.global_mean = float(d["_y"].mean())
        self.cell = d.groupby(self.keys)["_y"].mean().to_dict()
        if len(self.keys) > 1:
            self.parent = d.groupby(self.keys[:-1])["_y"].mean().to_dict()
        return self

    def predict(self, df):
        out = np.empty(len(df))
        keys = list(zip(*[df[k].values for k in self.keys]))
        parents = list(zip(*[df[k].values for k in self.keys[:-1]])) if len(self.keys) > 1 else None
        for i, k in enumerate(keys):
            v = self.cell.get(k)
            if v is None and parents is not None:
                v = self.parent.get(parents[i])
            out[i] = self.global_mean if v is None else v
        return np.clip(out, 0, None)


class KernelNW:
    """Nadaraya-Watson estimator inside (sku, slot) blocks on scaled numeric features."""

    def __init__(self, h=0.2, block=("sku_id", "slot_id"), cols=(1, 2)):
        self.h = h
        self.block = list(block)
        self.cols = list(cols)  # indices into the scaled numeric block
        self.store = {}
        self.block_mean = {}
        self.global_mean = 0.0

    def fit(self, X, y, df):
        self.global_mean = float(np.mean(y))
        sub = X[:, self.cols]
        d = df[self.block].astype(str).agg("|".join, axis=1).values
        for b in np.unique(d):
            m = d == b
            self.store[b] = (sub[m], np.asarray(y, float)[m])
            self.block_mean[b] = float(np.mean(y[m]))
        return self

    def predict(self, X, df):
        sub = X[:, self.cols]
        d = df[self.block].astype(str).agg("|".join, axis=1).values
        out = np.empty(len(df))
        for i, b in enumerate(d):
            if b not in self.store:
                out[i] = self.global_mean
                continue
            xs, ys = self.store[b]
            w = np.exp(-np.sum((xs - sub[i]) ** 2, axis=1) / (2 * self.h ** 2))
            s = w.sum()
            out[i] = self.block_mean[b] if s < 1e-8 else float(np.dot(w, ys) / s)
        return np.clip(out, 0, None)


class KNN:
    def __init__(self, k=20, weights="distance"):
        self.model = KNeighborsRegressor(n_neighbors=k, weights=weights, n_jobs=-1)

    def fit(self, X, y, **kw):
        self.model.fit(X, y)
        return self

    def predict(self, X, **kw):
        return np.clip(self.model.predict(X), 0, None)


class BlockKNN:
    """KNN inside (sku, slot) blocks, distance only on discount and inventory."""

    def __init__(self, k=20, block=("sku_id", "slot_id"), cols=(1, 2)):
        self.k = k
        self.block = list(block)
        self.cols = list(cols)
        self.store = {}
        self.block_mean = {}
        self.global_mean = 0.0

    def fit(self, X, y, df):
        self.global_mean = float(np.mean(y))
        sub = X[:, self.cols]
        d = df[self.block].astype(str).agg("|".join, axis=1).values
        for b in np.unique(d):
            m = d == b
            self.store[b] = (sub[m], np.asarray(y, float)[m])
            self.block_mean[b] = float(np.mean(y[m]))
        return self

    def predict(self, X, df):
        sub = X[:, self.cols]
        d = df[self.block].astype(str).agg("|".join, axis=1).values
        out = np.empty(len(df))
        for i, b in enumerate(d):
            if b not in self.store:
                out[i] = self.global_mean
                continue
            xs, ys = self.store[b]
            dist = np.sum((xs - sub[i]) ** 2, axis=1)
            k = min(self.k, len(ys))
            idx = np.argpartition(dist, k - 1)[:k]
            out[i] = float(np.mean(ys[idx]))
        return np.clip(out, 0, None)
