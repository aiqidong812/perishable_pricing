"""Mechanical checks for the independent replay.

This does not establish scientific validity. It checks the accounting and
transition identities that the simulator can verify exactly for one seed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .replay import B_LOG, build_episodes, load_metadata, simulate_seed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments3/results/ope_validation/phase2_replay_checks.json"


def main() -> None:
    _, sku, store = load_metadata()
    log = pd.read_csv(B_LOG, encoding="utf-8-sig", parse_dates=["date"])
    report = {}
    for mode in ("b_conditional", "dgp"):
        episodes = build_episodes(mode, sku, store, log)
        report[mode] = {}
        for policy, eps in (("behavior", 0.15), ("fixed_09", 0.10), ("time_rule", 0.10), ("dynamic", 0.10)):
            totals, rows = simulate_seed(
                7, episodes, mode=mode, sku=sku, store=store,
                policy=policy, epsilon=eps, collect_rows=True,
            )
            rows = rows.copy()
            rows["episode"] = rows["date"].astype(str) + "|" + rows["store_id"] + "|" + rows["sku_id"]
            checks = {
                "row_profit": bool(np.allclose(rows["profit"], rows["revenue"] - rows["cogs"] - rows["waste_cost"], atol=1e-9)),
                "row_inventory": bool(np.allclose(
                    rows["inventory_start"],
                    rows["sold"] + rows["ending_inventory"] + rows["expired"], atol=1e-9
                )),
                "totals_match_rows": bool(
                    np.isclose(totals["profit"], rows["profit"].sum())
                    and np.isclose(totals["revenue"], rows["revenue"].sum())
                    and np.isclose(totals["cogs"], rows["cogs"].sum())
                    and np.isclose(totals["waste_cost"], rows["waste_cost"].sum())
                    and totals["sold"] == int(rows["sold"].sum())
                    and totals["waste"] == int(rows["waste_units"].sum())
                ),
                "produced_equals_sold_plus_waste": bool(totals["produced"] == totals["sold"] + totals["waste"]),
                "episode_conservation": bool(
                    all(
                        int(g.loc[g["slot_id"] == 1, "inventory_start"].iloc[0]) == int(g["sold"].sum() + g["waste_units"].sum())
                        for _, g in rows.groupby("episode")
                    )
                ),
                "slot_transition": bool(
                    all(
                        np.array_equal(
                            g["inventory_start"].iloc[1:].to_numpy(),
                            g["ending_inventory"].iloc[:-1].to_numpy(),
                        )
                        for _, g in rows.groupby("episode")
                    )
                ),
                "expiry_rule": bool(
                    (rows.loc[rows["shelf_life_remaining_h"] <= 0, "expired"]
                     == rows.loc[rows["shelf_life_remaining_h"] <= 0, "inventory_start"]).all()
                    and (rows.loc[rows["shelf_life_remaining_h"] > 0, "expired"] == 0).all()
                ),
                "stockout_flag": bool(
                    (rows["stockout"] == ((rows["inventory_start"] - rows["expired"] > 0) & (rows["ending_inventory"] == 0)).astype(int)).all()
                ),
                "rows": int(len(rows)),
                "episodes": int(rows["episode"].nunique()),
                "produced": int(totals["produced"]),
            }
            report[mode][policy] = checks
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
