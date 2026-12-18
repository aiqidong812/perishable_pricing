from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pygam import LinearGAM, PoissonGAM, f, s, te
from sklearn.linear_model import LinearRegression

from .data import CAT, LABEL, NUM


@dataclass
class GAMModel:
    family: str = "poisson"
    lam: float = 10.0
    interaction: bool = False
    n_splines: tuple[int, int, int, int] = (8, 10, 8, 10)
    model: object | None = field(default=None, init=False)
    fit_seconds: float = field(default=0.0, init=False)

    def _terms(self):
        terms = (s(0, n_splines=self.n_splines[0])
                 + s(1, n_splines=self.n_splines[1])
                 + s(2, n_splines=self.n_splines[2])
                 + s(3, n_splines=self.n_splines[3])
                 + f(4) + f(5) + f(6) + f(7) + f(8))
        if self.interaction:
            # Pre-specified business interaction: discount x inventory.
            terms = terms + te(0, 1, n_splines=[5, 5])
        return terms

    def fit(self, X, y):
        cls = LinearGAM if self.family == "gaussian" else PoissonGAM
        t0 = time.time()
        self.model = cls(self._terms(), lam=self.lam).fit(np.asarray(X, float), np.asarray(y, float))
        self.fit_seconds = time.time() - t0
        return self

    def predict(self, X) -> np.ndarray:
        return np.clip(np.asarray(self.model.predict(np.asarray(X, float)), float), 0, None)

    def summary(self) -> dict:
        m = self.model
        st = m.statistics_
        def num(key):
            v = st.get(key, np.nan)
            return float(np.nan if v is None else v)
        def clean(v):
            if v is None:
                return None
            if isinstance(v, dict):
                return {str(k): clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            try:
                return float(v)
            except (TypeError, ValueError):
                return str(v)
        idx = 0
        terms = []
        for t in m.terms:
            k = int(t.n_coefs)
            edof = float(np.sum(np.asarray(st["edof_per_coef"])[idx:idx + k]))
            terms.append({"term": str(t), "n_coefs": k, "edof": edof})
            idx += k
        return {
            "family": self.family,
            "lam": self.lam,
            "interaction": self.interaction,
            "n_splines": list(self.n_splines),
            "edf_total": num("edof"),
            "aic": num("AIC"),
            "aicc": num("AICc"),
            "gcv": num("GCV"),
            "pseudo_r2": clean(st.get("pseudo_r2")),
            "deviance": num("deviance"),
            "fit_seconds": float(self.fit_seconds),
            "terms": terms,
        }


class LinearModel:
    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X, y):
        self.model.fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def predict(self, X):
        return np.clip(self.model.predict(np.asarray(X, float)), 0, None)


class LGBMModel:
    def __init__(self, **params):
        from lightgbm import LGBMRegressor
        self.params = dict(params)
        self.model = None
        self.best_iteration = None
        self.fit_seconds = 0.0

    def fit(self, X, y, Xval=None, yval=None):
        from lightgbm import early_stopping
        t0 = time.time()
        p = dict(self.params)
        n_estimators = int(p.pop("n_estimators", 1200))
        self.model = LGBMModel._build(n_estimators, p)
        if Xval is not None:
            self.model.fit(
                np.asarray(X, float), np.asarray(y, float),
                eval_set=[(np.asarray(Xval, float), np.asarray(yval, float))],
                eval_metric="l1",
                callbacks=[early_stopping(50, verbose=False)],
            )
            self.best_iteration = int(self.model.best_iteration_ or n_estimators)
        else:
            self.model.fit(np.asarray(X, float), np.asarray(y, float))
            self.best_iteration = n_estimators
        self.fit_seconds = time.time() - t0
        return self

    @staticmethod
    def _build(n_estimators, params):
        from lightgbm import LGBMRegressor
        return LGBMRegressor(
            n_estimators=n_estimators,
            objective="regression_l1",
            random_state=20261218,
            n_jobs=2,
            verbose=-1,
            **params,
        )

    def predict(self, X):
        return np.clip(self.model.predict(np.asarray(X, float)), 0, None)


class KernelModel:
    """A3 NW/LL baseline on the same rows, using A3's 35-d representation."""
    def __init__(self, kind: str, h: float, cols: tuple[int, int]):
        from src3.kernel import KernelNW, LocalLinear
        self.kind = kind
        self.h = h
        self.cols = cols
        self.model = (KernelNW if kind == "NW" else LocalLinear)(h, cols)
        self.fit_seconds = 0.0

    def fit(self, X, y, df):
        t0 = time.time()
        self.model.fit(X, y, df)
        self.fit_seconds = time.time() - t0
        return self

    def predict(self, X, df):
        p, d = self.model.predict(X, df)
        return p, d


def metric_row(df: pd.DataFrame, pred, label: str = LABEL, model: str = "") -> dict:
    y = df[label].to_numpy(float)
    p = np.clip(np.asarray(pred, float), 0, None)
    e = np.abs(p - y)
    a = df["discount_rate"].to_numpy(float)
    out = {
        "model": model,
        "label": label,
        "n": int(len(df)),
        "MAE": float(e.mean()),
        "RMSE": float(np.sqrt(np.mean((p - y) ** 2))),
        "WAPE": float(e.sum() / max(np.abs(y).sum(), 1e-9)),
        "Bias": float((p - y).mean()),
        "R2": float(1 - np.sum((y - p) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-9)),
        "n_a04": int((a == 0.4).sum()),
        "MAE_a04": float(e[a == 0.4].mean()) if (a == 0.4).any() else np.nan,
        "Bias_a04": float((p[a == 0.4] - y[a == 0.4]).mean()) if (a == 0.4).any() else np.nan,
        "n_boundary": int((a <= 0.5).sum()),
        "MAE_boundary": float(e[a <= 0.5].mean()) if (a <= 0.5).any() else np.nan,
        "MAE_interior": float(e[a >= 0.7].mean()) if (a >= 0.7).any() else np.nan,
    }
    return out


def by_discount(df: pd.DataFrame, pred, label: str = LABEL, model: str = "") -> pd.DataFrame:
    y = df[label].to_numpy(float)
    p = np.clip(np.asarray(pred, float), 0, None)
    out = pd.DataFrame({"discount_rate": df["discount_rate"].to_numpy(float),
                        "abs_error": np.abs(p - y), "signed_error": p - y,
                        "actual": y, "pred": p})
    g = out.groupby("discount_rate", as_index=False).agg(
        n=("actual", "size"), MAE=("abs_error", "mean"),
        Bias=("signed_error", "mean"), actual_mean=("actual", "mean"),
        pred_mean=("pred", "mean"),
    )
    g["model"] = model
    return g
