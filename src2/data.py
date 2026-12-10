"""Data pipeline (assignment 2). Absolute paths; all-row vs valid-decision loaders."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
LABEL = "demand_realized"
CAT = ["store_id", "sku_id", "category", "slot_key", "weekday_key", "weather"]
NUM = ["list_price", "discount_rate", "inventory_start", "shelf_life_remaining_h"]
KEYS = ["date", "store_id", "sku_id", "slot_id"]


def load_all() -> pd.DataFrame:
    """All 20,160 rows, including slots with no sellable stock (for replay)."""
    d = pd.read_csv(CSV, encoding="utf-8-sig")
    d["slot_key"] = d["slot_id"].astype(str)
    d["weekday_key"] = d["weekday"].astype(str)
    d["discount_bin"] = pd.cut(
        d["discount_rate"], bins=[-0.01, 0.7, 0.85, 1.01],
        labels=["deep", "mid", "full"], right=True,
    ).astype(str)
    return d


def load_valid_decisions() -> pd.DataFrame:
    """16,491 rows with sellable stock; used for training and prediction metrics."""
    d = load_all()
    return d[d.action_valid == 1].copy()


def split_frames(d: pd.DataFrame):
    return d[d.split == "train"].copy(), d[d.split == "val"].copy(), d[d.split == "test"].copy()


def fit_encoder(tr: pd.DataFrame):
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[CAT])
    sc = StandardScaler().fit(tr[NUM].astype(float))
    return ohe, sc


def transform(df: pd.DataFrame, ohe, sc) -> np.ndarray:
    return np.hstack([ohe.transform(df[CAT]), sc.transform(df[NUM].astype(float))])


def build_matrices(tr, va, te):
    ohe, sc = fit_encoder(tr)
    names = list(ohe.get_feature_names_out(CAT)) + NUM
    return transform(tr, ohe, sc), transform(va, ohe, sc), transform(te, ohe, sc), names


def metrics(y, yhat):
    y = np.asarray(y, float)
    yhat = np.clip(np.asarray(yhat, float), 0, None)
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(y))
    wape = float(np.sum(np.abs(err)) / denom) if denom > 0 else float("nan")
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "WAPE": round(wape, 4)}
