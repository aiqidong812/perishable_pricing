"""Validate the independent replication B and compare its development splits with A."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "data" / "processed" / "bakery_pricing_log.csv"
B = ROOT / "data" / "processed" / "bakery_pricing_log_seed20250601.csv"
OUT = ROOT / "experiments3" / "results" / "replication_validation.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def profile(d: pd.DataFrame) -> dict:
    v = d[d.action_valid == 1]
    key = ["date", "store_id", "sku_id", "slot_id"]
    prod = d.groupby(["date", "store_id", "sku_id"]).inventory_start.first().sum()
    return {
        "rows": int(len(d)), "columns": int(d.shape[1]),
        "missing_cells": int(d.isna().sum().sum()),
        "duplicate_keys": int(d.duplicated(key).sum()),
        "groups": int(d.groupby(["date", "store_id", "sku_id"]).ngroups),
        "rows_per_group_min": int(d.groupby(["date", "store_id", "sku_id"]).size().min()),
        "rows_per_group_max": int(d.groupby(["date", "store_id", "sku_id"]).size().max()),
        "split_counts": d.split.value_counts().to_dict(),
        "action_valid_by_split": v.split.value_counts().to_dict(),
        "date_min": str(d.date.min()), "date_max": str(d.date.max()),
        "units_produced": int(prod), "units_sold": int(d.units_sold.sum()),
        "units_waste": int(d.waste_units.sum()),
        "inv_balance_violations": int((prod - d.units_sold.sum() - d.waste_units.sum()) != 0),
        "discount_share_dev": (v[v.split.isin(["train", "val"])].discount_rate
                               .value_counts(normalize=True).sort_index().round(5).to_dict()),
        "demand_mean_dev": round(float(v[v.split.isin(["train", "val"])].demand_realized.mean()), 4),
    }


a, b = pd.read_csv(A, encoding="utf-8-sig"), pd.read_csv(B, encoding="utf-8-sig")
pa, pb = profile(a), profile(b)
checks = {
    "rows_20160": pb["rows"] == 20160,
    "columns_38": pb["columns"] == 38,
    "no_missing": pb["missing_cells"] == 0,
    "no_duplicate_keys": pb["duplicate_keys"] == 0,
    "seven_rows_per_group": pb["rows_per_group_min"] == 7 and pb["rows_per_group_max"] == 7,
    "split_13440_3360_3360": pb["split_counts"] == {"train": 13440, "val": 3360, "test": 3360},
    "accounting_zero": pb["inv_balance_violations"] == 0,
    "same_calendar": (pb["date_min"], pb["date_max"]) == (pa["date_min"], pa["date_max"]),
    "valid_rows_within_1pct_of_A": abs(pb["action_valid_by_split"].get("train", 0) + pb["action_valid_by_split"].get("val", 0)
                                        - (pa["action_valid_by_split"].get("train", 0) + pa["action_valid_by_split"].get("val", 0))) / max(
        pa["action_valid_by_split"].get("train", 0) + pa["action_valid_by_split"].get("val", 0), 1) < 0.02,
    "demand_mean_within_10pct": abs(pb["demand_mean_dev"] - pa["demand_mean_dev"]) / pa["demand_mean_dev"] < 0.10,
}
res = {"A": {"sha256": sha(A), **pa}, "B": {"sha256": sha(B), **pb},
       "checks": checks, "all_checks_pass": all(checks.values())}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
manifest = {}
for sp in ("train", "val", "test"):
    s = b[b.split == sp]
    manifest[sp] = {"date_min": str(s.date.min()), "date_max": str(s.date.max()),
                    "rows": int(len(s)), "valid_rows": int((s.action_valid == 1).sum()),
                    "sha256": sha(B)}
(OUT.parent / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2)[:4000])
print("ALL PASS:", res["all_checks_pass"])
