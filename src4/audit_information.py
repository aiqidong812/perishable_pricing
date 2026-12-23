"""B5: information-boundary audit.

Checks that the policy feature matrix contains no oracle/outcome column and
that changing latent/outcome values does not change the policy-visible design.
Writes only to experiments4/results/audit.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src4.data import CAT, FORBIDDEN, NUM, design, load, make_codes, prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments4" / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    allrows, valid, tr, va, te = prepare()
    codes = make_codes(tr)
    base = allrows[allrows["split"] == "test"].copy().reset_index(drop=True)
    X0, names = design(base, codes)
    assert not (set(names) & FORBIDDEN), f"forbidden feature in design: {set(names) & FORBIDDEN}"
    assert names == NUM + CAT, names

    # Perturb every oracle/outcome column.  The design must not change.
    perturbed = base.copy()
    for c in FORBIDDEN:
        if c in perturbed.columns:
            if pd.api.types.is_numeric_dtype(perturbed[c]):
                perturbed[c] = perturbed[c].astype(float) + 12345.0
            else:
                perturbed[c] = "__ORACLE_PERTURBED__"
    X1, names1 = design(perturbed, codes)
    assert np.array_equal(X0, X1), "policy design changed when oracle/outcome columns were perturbed"
    assert names1 == names

    # The original forecast is a prior-day expanding mean of observed units,
    # not the current/future demand.  Read the source as documentary evidence.
    sim_src = (ROOT / "scripts" / "05_simulate.py").read_text(encoding="utf-8")
    forecast_ok = bool(re.search(r"shift\(1\)\.expanding\(min_periods=1\)\.mean\(\)", sim_src))
    assert forecast_ok, "could not verify prior-day expanding forecast in simulator"

    rows = [
        ("policy_visible", "discount_rate", "yes", "current candidate action; set by policy"),
        ("policy_visible", "inventory_start", "yes", "current on-hand inventory at slot start"),
        ("policy_visible", "shelf_life_remaining_h", "yes", "clock/age state, not a policy outcome"),
        ("policy_visible", "demand_forecast", "yes", "prior-day expanding mean of observed units_sold; initialized from pre-test history"),
        ("policy_visible", "sku_id, store_id, slot_id, is_weekend, weather", "yes", "observed context"),
        ("policy_visible", "list_price, unit_cost", "yes", "price list and cost"),
        ("policy_invisible", "demand_mean_latent", "no", "environment conditional mean; used only by mu_for to generate demand"),
        ("policy_invisible", "demand_realized", "no", "post-decision outcome; label only"),
        ("policy_invisible", "units_sold (same day)", "no", "post-decision censored sales; only prior days enter forecast"),
        ("policy_invisible", "lost_sales, ending_inventory, waste_units, profit", "no", "post-decision outcomes"),
        ("policy_invisible", "daily_shock, action_prob, heuristic_action", "no", "generator/behavior internals"),
        ("environment_only", "demand_mean_latent", "env", "allowed for counterfactual demand generation; never a policy feature"),
        ("environment_only", "daily_shock", "env", "generator shock; never a policy feature"),
        ("environment_only", "NB random draw u", "env", "common random numbers; not visible to policy"),
        ("environment_only", "day-store factor", "env", "fallback for action_valid=0 rows; not visible to policy"),
    ]
    info = pd.DataFrame(rows, columns=["boundary", "item", "visible_to_policy", "evidence"])
    info.to_csv(OUT / "information_boundary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_test_rows": int(len(base)),
        "feature_names": names,
        "forbidden_features_present": sorted(set(names) & FORBIDDEN),
        "design_unchanged_after_oracle_perturbation": True,
        "forecast_source_check": forecast_ok,
        "data_A_sha256": file_sha(ROOT / "data" / "processed" / "bakery_pricing_log.csv"),
        "note": "policy-visible design excludes FORBIDDEN; latent is used only in environment demand generation",
    }
    (OUT / "information_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(info.to_string(index=False))
    print("\nPASS: feature design excludes oracle/outcome; perturbation invariant.")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
