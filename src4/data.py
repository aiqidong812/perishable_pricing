"""Assignment 4 data access and leakage checks.

The main label is the simulator's potential demand (`demand_realized`).  It is
an oracle label available only in simulation; `units_sold` is kept as a
secondary, censored deployment proxy.  No outcome or post-decision variable is
used as a feature.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_A = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
DATA_B = ROOT / "data" / "processed" / "bakery_pricing_log_seed20250601.csv"

LABEL = "demand_realized"
SECONDARY = "units_sold"

NUM = ["discount_rate", "inventory_start", "shelf_life_remaining_h", "demand_forecast"]
CAT = ["sku_id", "store_id", "slot_id", "is_weekend", "weather"]
CAT_LABELS = {
    "sku_id": "SKU",
    "store_id": "Store",
    "slot_id": "Time slot",
    "is_weekend": "Weekend",
    "weather": "Weather",
}

FORBIDDEN = {
    "demand_mean_latent", "demand_realized", "units_sold", "lost_sales",
    "ending_inventory", "waste_units", "revenue", "cogs", "waste_cost",
    "profit", "stockout_flag", "censored_flag", "action_prob",
    "heuristic_action", "daily_shock", "expired_units",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path: Path = DATA_A) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig")
    for c in ("slot_id", "is_weekend"):
        d[c] = d[c].astype(str)
    missing = [c for c in NUM + CAT + [LABEL, SECONDARY, "date", "split", "action_valid"]
               if c not in d.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if FORBIDDEN & set(NUM + CAT):
        raise AssertionError("an outcome column leaked into features")
    return d


def valid(d: pd.DataFrame) -> pd.DataFrame:
    return d[d["action_valid"] == 1].copy()


def split(d: pd.DataFrame):
    tr, va, te = (d[d["split"] == s].copy() for s in ("train", "val", "test"))
    if not (tr["date"].max() < va["date"].min() and va["date"].max() < te["date"].min()):
        raise AssertionError("split dates overlap")
    return tr, va, te


def prepare(path: Path = DATA_A):
    d = load(path)
    v = valid(d)
    tr, va, te = split(v)
    return d, v, tr, va, te


def make_codes(tr: pd.DataFrame) -> dict[str, dict[str, int]]:
    codes = {}
    for c in CAT:
        levels = sorted(tr[c].astype(str).unique())
        codes[c] = {v: i for i, v in enumerate(levels)}
    return codes


def design(df: pd.DataFrame, codes: dict[str, dict[str, int]]):
    """Numeric features followed by integer-coded factors, for pyGAM."""
    Xn = df[NUM].astype(float).to_numpy()
    Xc = []
    for c in CAT:
        s = df[c].astype(str)
        unknown = sorted(set(s) - set(codes[c]))
        if unknown:
            raise ValueError(f"unseen category in {c}: {unknown}")
        Xc.append(s.map(codes[c]).to_numpy())
    X = np.column_stack([Xn] + Xc).astype(float)
    names = NUM + CAT
    return X, names


def design_ohe(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[CAT])
    def one(d):
        return np.column_stack([d[NUM].astype(float).to_numpy(), enc.transform(d[CAT])])
    names = NUM + list(enc.get_feature_names_out(CAT))
    return one(tr), one(va), one(te), enc, names


def level_lookup(codes: dict[str, dict[str, int]]) -> dict[str, dict[int, str]]:
    return {c: {i: v for v, i in m.items()} for c, m in codes.items()}
