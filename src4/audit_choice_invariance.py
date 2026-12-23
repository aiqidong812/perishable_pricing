"""Check that choose_action is invariant to oracle/outcome fields.

Uses dummy predictors so the test isolates the policy code from model fitting.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src4.data import prepare
from src4.replay_v2 import choose_action

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments4" / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)


class Dummy:
    def predict(self, M):
        return np.full(len(M), 5.0, dtype=float)


def main():
    allrows, valid, tr, va, te = prepare()
    full = allrows[allrows["split"] == "test"].reset_index(drop=True)
    rows = full[(full["action_valid"] == 1) & (full["inventory_start"] > 0)].copy()
    checks = []
    for _, row in rows.head(20).iterrows():
        for policy in ("guardrail_gam", "myopic_gam", "myopic_lgbm"):
            base = np.array([1.0, 10.0, 20.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0], float)
            args = (row.copy(), 0, int(row["inventory_start"]), int(row["inventory_start"]),
                    int(row["inventory_start"]), 5.0, base, base, Dummy(), Dummy())
            a0, p0 = choose_action(policy, *args)
            mut = row.copy()
            for c in ("demand_mean_latent", "demand_realized", "units_sold", "lost_sales", "daily_shock"):
                if c in mut.index:
                    mut[c] = float(mut[c]) + 9999.0
            a1, p1 = choose_action(policy, mut, 0, int(row["inventory_start"]),
                                   int(row["inventory_start"]), int(row["inventory_start"]),
                                   5.0, base, base, Dummy(), Dummy())
            checks.append({
                "date": str(row["date"]), "slot_id": int(row["slot_id"]), "policy": policy,
                "action_before": a0, "action_after": a1,
                "pred_before": p0, "pred_after": p1,
                "same": bool(a0 == a1 and (np.isnan(p0) and np.isnan(p1) or p0 == p1)),
            })
    df = pd.DataFrame(checks)
    df.to_csv(OUT / "choice_invariance.csv", index=False, encoding="utf-8-sig")
    summary = {"n_checks": int(len(df)), "all_same": bool(df["same"].all()),
               "n_different": int((~df["same"]).sum()),
               "note": "oracle/outcome fields perturbed by +9999; choose_action must not change"}
    (OUT / "choice_invariance.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["all_same"]:
        print(df[~df["same"]].to_string(index=False))


if __name__ == "__main__":
    main()
