"""Pre-registered coverage / calibration gates for data version C (P2 design).

Checks G1-G5 from `reports3/dataset_c_design.md` on the generated C log. Only
action covariates/counts and the generator summary are inspected: no model is
fitted, and data A/B are read-only references (B summary only).

Run from the repository root:

    python experiments3/scripts/22_c_acceptance_gates.py

Writes `experiments3/results/version_c/c_acceptance_gates.json`; exit code 1
if any gate fails.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
C_CSV = ROOT / "data/processed/version_c/bakery_pricing_log_C_seed20260701.csv"
C_SUMMARY = ROOT / "experiments3/results/version_c/sim_summary_seed20260701.json"
B_SUMMARY = ROOT / "experiments3/results/sim_summary_seed20250601.json"
OUT_JSON = ROOT / "experiments3/results/version_c/c_acceptance_gates.json"

SKUS8 = ["BAG", "BGL", "CAK", "CRO", "DAN", "SAN", "SOU", "TOA"]
A04_INDEX = 6  # DISCOUNTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    d = pd.read_csv(C_CSV, encoding="utf-8-sig")
    c_sum = json.loads(C_SUMMARY.read_text(encoding="utf-8"))
    b_sum = json.loads(B_SUMMARY.read_text(encoding="utf-8"))

    t = d[(d.split == "test") & (d.action_valid == 1)]
    v = d[d.action_valid == 1]
    disc = t.discount_rate.round(3)
    t4 = t[disc == 0.4]
    per4 = t4.groupby("sku_id").size().reindex(SKUS8).fillna(0).astype(int)
    tb = t[disc <= 0.5]
    perb = tb.groupby("sku_id").size().reindex(SKUS8).fillna(0).astype(int)

    prob_vals = sorted(v.action_prob.round(4).unique().tolist())
    heur_max_idx = int(v.heuristic_action.max())
    heur_at_a04 = int((v.heuristic_action == A04_INDEX).sum())
    min_disc_by_sku = v.groupby("sku_id").discount_rate.min().round(3).to_dict()

    b_profit = float(b_sum["total_profit"])
    profit_lo, profit_hi = 0.97 * b_profit, 1.03 * b_profit

    gates = {
        "G1_sku_coverage": {
            "n_skus_with_a04_test": {"value": int((per4 > 0).sum()), "threshold": "== 8"},
            "n_skus_ge5_a04_test": {"value": int((per4 >= 5).sum()), "threshold": ">= 6"},
            "total_a04_test": {"value": int(len(t4)), "threshold": ">= 70"},
            "pass": bool((per4 > 0).sum() == 8 and (per4 >= 5).sum() >= 6 and len(t4) >= 70),
        },
        "G2_effective_days": {
            "a04_test_days": {"value": int(t4.date.nunique()), "threshold": ">= 35"},
            "test_days": {"value": int(t.date.nunique())},
            "degradation_rule_triggered": {"value": bool(len(t4) < 20 or t4.date.nunique() < 20)},
            "pass": bool(t4.date.nunique() >= 35 and not (len(t4) < 20 or t4.date.nunique() < 20)),
        },
        "G3_boundary_rows": {
            "boundary_test_rows": {"value": int(len(tb)), "threshold": ">= 180"},
            "boundary_min_sku": {"value": int(perb.min()), "threshold": ">= 10"},
            "pass": bool(len(tb) >= 180 and perb.min() >= 10),
        },
        "G4_policy_structure": {
            "heuristic_rows_at_a04": {"value": heur_at_a04, "threshold": "== 0"},
            "heuristic_max_index": {"value": heur_max_idx, "threshold": "== 5 (0.5)"},
            "action_prob_values": {"value": prob_vals, "threshold": "[0.0214, 0.8714]"},
            "all_skus_min_discount_04": {"value": bool(all(abs(x - 0.4) < 1e-9 for x in min_disc_by_sku.values())),
                                         "threshold": "True"},
            "pass": bool(heur_at_a04 == 0 and heur_max_idx == 5
                         and prob_vals == [0.0214, 0.8714]
                         and all(abs(x - 0.4) < 1e-9 for x in min_disc_by_sku.values())),
        },
        "G5_calibration_vs_B": {
            "waste_rate": {"value": float(c_sum["waste_rate"]), "threshold": "[0.09, 0.12]",
                           "b_value": float(b_sum["waste_rate"])},
            "stockout_row_share_valid": {"value": float(c_sum["stockout_row_share_valid"]),
                                         "threshold": "<= 0.11",
                                         "b_value": float(b_sum["stockout_row_share_valid"])},
            "total_profit": {"value": float(c_sum["total_profit"]),
                             "threshold": f"[{profit_lo:.2f}, {profit_hi:.2f}] (+-3% of B)",
                             "b_value": b_profit},
            "pass": bool(0.09 <= float(c_sum["waste_rate"]) <= 0.12
                         and float(c_sum["stockout_row_share_valid"]) <= 0.11
                         and profit_lo <= float(c_sum["total_profit"]) <= profit_hi),
        },
    }
    overall = all(g["pass"] for g in gates.values())
    out = {
        "version": "C",
        "csv": str(C_CSV.relative_to(ROOT)).replace("\\", "/"),
        "csv_sha256": sha(C_CSV),
        "n_test_valid_rows": int(len(t)),
        "per_sku_a04_test": per4.to_dict(),
        "per_sku_boundary_test": perb.to_dict(),
        "gates": gates,
        "overall_pass": bool(overall),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"C log: {out['csv']}  sha256={out['csv_sha256'][:12]}...")
    print(f"test valid rows={len(t)}; a=0.4 test rows={len(t4)}; days with a=0.4={t4.date.nunique()}/{t.date.nunique()}")
    print("per-SKU a=0.4 test:", per4.to_dict())
    print("per-SKU boundary a<=0.5 test:", perb.to_dict())
    for name, g in gates.items():
        status = "PASS" if g["pass"] else "FAIL"
        details = ", ".join(f"{k}={v.get('value')}"
                            for k, v in g.items() if isinstance(v, dict) and "value" in v)
        print(f"[{status}] {name}: {details}")
    print("OVERALL:", "PASS" if overall else "FAIL")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
