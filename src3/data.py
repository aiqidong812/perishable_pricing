"""Data access for assignment 3.

Feature and split definitions follow assignment 2 (`src2/data.py`, branch
assignment2_review, commit 854ca3b; read-only) so that NW/LL comparisons are
on the same rows and the same 35-dimensional feature matrix.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
A_CSV = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
B_CSV = ROOT / "data" / "processed" / "bakery_pricing_log_seed20250601.csv"
C_CSV = ROOT / "data" / "processed" / "version_c" / "bakery_pricing_log_C_seed20260701.csv"

VERSION_DATA = {"A": A_CSV, "B": B_CSV, "C": C_CSV}
VERSION_RESULTS = {
    "B": ROOT / "experiments3" / "results",
    "C": ROOT / "experiments3" / "results" / "version_c",
}


def csv_for(version: str = "B") -> Path:
    """Data CSV for a pipeline version (default B, the frozen confirmation set)."""
    return VERSION_DATA[version]


def results_dir_for(version: str = "B") -> Path:
    """Output directory for a pipeline version; version C never writes B's root dir."""
    return VERSION_RESULTS[version]


def config_for(version: str = "B") -> Path:
    """Frozen-config path for a pipeline version."""
    if version == "B":
        return results_dir_for("B") / "frozen_config.json"
    return results_dir_for(version) / f"frozen_config_{version}.json"

LABEL = "demand_realized"
CAT = ["store_id", "sku_id", "category", "slot_key", "weekday_key", "weather"]
NUM = ["list_price", "discount_rate", "inventory_start", "shelf_life_remaining_h"]
KEYS = ["date", "store_id", "sku_id", "slot_id"]


def load(path: Path = B_CSV) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig")
    d["slot_key"] = d["slot_id"].astype(str)
    d["weekday_key"] = d["weekday"].astype(str)
    d["discount_bin"] = pd.cut(
        d["discount_rate"], bins=[-0.01, 0.7, 0.85, 1.01],
        labels=["deep", "mid", "full"], right=True,
    ).astype(str)
    return d


def valid_only(d: pd.DataFrame) -> pd.DataFrame:
    return d[d["action_valid"] == 1].copy()


def splits(d: pd.DataFrame):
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


def metrics(y, yhat) -> dict:
    y = np.asarray(y, float)
    yhat = np.clip(np.asarray(yhat, float), 0, None)
    e = np.abs(y - yhat)
    return {"MAE": float(e.mean()), "RMSE": float(np.sqrt(np.mean((y - yhat) ** 2))),
            "WAPE": float(e.sum() / max(np.abs(y).sum(), 1e-9)), "n": int(len(y))}
