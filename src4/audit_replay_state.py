"""Verify that replay_v2 forecasts use only each policy's prior-day sales.

Reads decisions_v2_single.csv and the raw log.  Recomputes the expanding mean
from the policy's own simulated units_sold and compares it with the forecast
stored at decision time.  Writes a machine-readable pass/fail artifact.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments4" / "results" / "replay_v2"
RAW = ROOT / "data" / "processed" / "bakery_pricing_log.csv"


def main():
    d = pd.read_csv(RES / "decisions_v2_single.csv", encoding="utf-8-sig")
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    pre = raw[raw["split"] != "test"]
    g = pre.groupby(["store_id", "sku_id", "slot_id"])["units_sold"]
    init_sum, init_cnt = g.sum(), g.count()

    rows = []
    for pol, dp in d.groupby("policy"):
        for key, kp in dp.groupby(["store_id", "sku_id", "slot_id"]):
            kp = kp.sort_values("date")
            s = float(init_sum.get(key, 0.0))
            c = int(init_cnt.get(key, 0))
            for _, r in kp.iterrows():
                expected = s / c if c > 0 else np.nan
                rows.append({
                    "policy": pol, "store_id": key[0], "sku_id": key[1],
                    "slot_id": int(key[2]), "date": r["date"],
                    "forecast": float(r["forecast"]), "expected": float(expected),
                    "abs_error": float(abs(float(r["forecast"]) - expected)),
                })
                s += float(r["units_sold"])
                c += 1
    out = pd.DataFrame(rows)
    out.to_csv(RES / "forecast_state_check.csv", index=False, encoding="utf-8-sig")
    summary = {
        "n_rows": int(len(out)),
        "n_policies": int(out["policy"].nunique()),
        "n_keys": int(out[["store_id", "sku_id", "slot_id"]].drop_duplicates().shape[0]),
        "max_abs_error": float(out["abs_error"].max()),
        "mean_abs_error": float(out["abs_error"].mean()),
        "first_date_max_abs_error": float(out[out.date == out.date.min()]["abs_error"].max()),
        "passed": bool(out["abs_error"].max() < 1e-9),
        "rule": "forecast at day t = (pre-test sum + own prior-day sales sum) / (pre-test count + own prior days)",
    }
    (RES / "forecast_state_check.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(out.sort_values("abs_error", ascending=False).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
