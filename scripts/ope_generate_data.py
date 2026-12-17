"""Generate exploration-controlled synthetic OPE logs.

For every exploration rate in {0.15, 0.30, 0.50} and every seed, writes
``data/ope_experiments/ope_log_eps{eps}_seed{seed}.csv.gz`` plus a ``.meta.json``
with the full generation config and support diagnostics.  Original A/B/C data
are never touched (they live under ``data/`` / ``data/processed/``).

Usage:
    py scripts/ope_generate_data.py
    py scripts/ope_generate_data.py --eps 0.15 0.30 --seeds 20250601 20250602
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src3.ope import policies as pol  # noqa: E402
from src3.ope import simulator as sim  # noqa: E402

DEFAULT_SEEDS = list(range(20250601, 20250611))  # ten seeds
DEFAULT_EPS = list(pol.EXPLORATION_RATES)


def _checks(df: pd.DataFrame, meta: dict, epsilon: float) -> dict:
    """Accounting and probability checks stored with each log."""
    valid_mask = (df["action_valid"] == 1).to_numpy()
    v = df[valid_mask]
    inp = pol.row_policy_inputs(df)
    feas = pol.feasible_matrix(inp["list_price"], inp["unit_cost"])
    rule = pol.rule_indices("behavior", **inp)
    p = pol.action_prob_at(rule[valid_mask], v["action_index"].to_numpy(int),
                           feas[valid_mask], float(epsilon))
    inv_viol = int((v["inventory_start"] != v["units_sold"] + v["ending_inventory"] + v["expired_units"]).sum())
    profit_err = float((df["revenue"] - df["cogs"] - df["waste_cost"] - df["profit"]).abs().max())
    mask_match = bool(np.array_equal(
        np.array([pol.feasible_mask_int(r) for r in feas]), df["feasible_mask"].to_numpy()
    ))
    # explicit chaining check: slot t+1 inventory_start == slot t ending_inventory within episode
    inv_next = df.groupby(["date", "store_id", "sku_id"], sort=False)["ending_inventory"].shift(-1)
    chained = df.groupby(["date", "store_id", "sku_id"], sort=False)["inventory_start"].shift(-1)
    chain_viol = int((inv_next.notna() & (inv_next != chained)).sum())
    return {
        "max_action_prob_abs_error": float(np.abs(p - v["action_prob"].to_numpy()).max()),
        "inventory_identity_violations": inv_viol,
        "slot_chaining_violations": chain_viol,
        "max_profit_accounting_error": profit_err,
        "feasible_mask_matches_rule": mask_match,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", nargs="+", type=float, default=DEFAULT_EPS)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--data-dir", type=Path, default=sim.DATA_DIR)
    ap.add_argument("--force", action="store_true", help="regenerate existing logs")
    args = ap.parse_args()
    data_dir: Path = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for eps in args.eps:
        for seed in args.seeds:
            lp = sim.log_path(eps, seed, data_dir)
            mp = sim.meta_path(eps, seed, data_dir)
            df = None
            if lp.exists() and mp.exists() and not args.force:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                df = pd.read_csv(lp, parse_dates=["date"])
            else:
                t0 = time.time()
                df, meta = sim.generate_log(seed, float(eps))
                meta.update(sim.summarize_log(df))
                meta["gen_seconds"] = round(time.time() - t0, 2)
                meta["checks"] = _checks(df, meta, float(eps))
                meta["log_file"] = lp.name
                df.to_csv(lp, index=False, compression="gzip")
                mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            checks = meta.get("checks", {})
            valid = df[df["action_valid"] == 1]
            dist = valid["discount_rate"].value_counts(normalize=True).sort_index()
            row = {
                "exploration_rate": float(eps), "seed": int(seed), "log_file": lp.name,
                "n_rows": int(len(df)), "n_valid": int(len(valid)),
                "n_valid_train": int(((df["split"] == "train") & (df["action_valid"] == 1)).sum()),
                "n_valid_val": int(((df["split"] == "val") & (df["action_valid"] == 1)).sum()),
                "n_valid_test": int(((df["split"] == "test") & (df["action_valid"] == 1)).sum()),
                "action_coverage_trainval": float(meta.get("action_coverage_trainval", np.nan)),
                "discount_04_share": float(dist.get(0.4, 0.0)),
                "discount_05_share": float(dist.get(0.5, 0.0)),
                "discount_06_share": float(dist.get(0.6, 0.0)),
                "discount_10_share": float(dist.get(1.0, 0.0)),
                "total_profit": float(df["profit"].sum()),
                "total_revenue": float(df["revenue"].sum()),
                "units_waste": int(df["waste_units"].sum()),
                "units_produced": int(df.loc[df["slot_id"] == 1, "inventory_start"].sum()),
                "mean_action_prob": float(valid["action_prob"].mean()),
                **checks,
            }
            manifest_rows.append(row)
            print(f"eps={eps:.2f} seed={seed} rows={len(df)} valid={len(valid)} "
                  f"cov={row['action_coverage_trainval']:.3f} d04={row['discount_04_share']:.3f} "
                  f"prob_err={checks.get('max_action_prob_abs_error', float('nan')):.2e}", flush=True)

    manifest = pd.DataFrame(manifest_rows).sort_values(["exploration_rate", "seed"]).reset_index(drop=True)
    manifest.to_csv(data_dir / "ope_data_manifest.csv", index=False)

    # Common-random-number coupling check across exploration rates (same seed).
    crn_rows = []
    eps_sorted = sorted(set(args.eps))
    base_eps = eps_sorted[0]
    for seed in args.seeds:
        base_path = sim.log_path(base_eps, seed, data_dir)
        if not base_path.exists():
            continue
        base_df = pd.read_csv(base_path)
        s1 = base_df["slot_id"].to_numpy() == 1
        for eps in eps_sorted[1:]:
            p2 = sim.log_path(eps, seed, data_dir)
            if not p2.exists():
                continue
            df2 = pd.read_csv(p2)
            crn_rows.append({
                "seed": int(seed), "eps_a": float(base_eps), "eps_b": float(eps),
                "same_slot1_inventory": bool(np.array_equal(
                    base_df["inventory_start"].to_numpy()[s1], df2["inventory_start"].to_numpy()[s1])),
                "same_weather": bool(base_df["weather"].equals(df2["weather"])),
                "same_temperature": bool(np.allclose(base_df["temperature_c"], df2["temperature_c"])),
                "same_daily_shock": bool(np.allclose(base_df["daily_shock"], df2["daily_shock"])),
                "same_feasible_mask": bool(np.array_equal(base_df["feasible_mask"].to_numpy(),
                                                           df2["feasible_mask"].to_numpy())),
                "share_rows_action_changed": float(np.mean(
                    base_df["action_index"].to_numpy() != df2["action_index"].to_numpy())),
            })
    crn = pd.DataFrame(crn_rows)
    if len(crn):
        crn.to_csv(data_dir / "ope_crn_check.csv", index=False)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        commit = None
    config = {
        "policy_version": pol.POLICY_VERSION,
        "git_commit": commit,
        "exploration_rates": [float(e) for e in args.eps],
        "seeds": [int(s) for s in args.seeds],
        "n_days": sim.N_DAYS,
        "split_days": {"train": sim.TRAIN_DAYS, "val": sim.VAL_DAYS, "test": sim.TEST_DAYS},
        "target_eps": pol.TARGET_EPS,
        "target_policies": list(pol.TARGET_POLICIES),
        "data_dir": str(data_dir.relative_to(ROOT)) if data_dir.is_relative_to(ROOT) else str(data_dir),
        "n_logs": int(len(manifest)),
        "original_data_untouched": True,
        "crn_design": "SeedSequence(seed).spawn(3): env / demand / behavior; demand_u and policy uniforms "
                      "pre-generated per seed, independent of epsilon",
        "behavior_policy": {
            "rule": "raw_d = clip(1 - 0.55*util - 0.12*pt, 0.4, 1.0); nearest feasible",
            "expected_rest": "base * store_f * dow_factor * season_factor * weather_factor * sum(slot_share[t:]) "
                             "(observable; daily_shock excluded)",
            "mix": "pi(a|s) = (1-eps)*1[a=rule(s)] + eps/|A(s)| for a in feasible A(s)",
        },
    }
    (data_dir / "ope_experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nwrote {len(manifest)} logs to {data_dir}")
    if len(manifest):
        print(manifest.groupby("exploration_rate")[[
            "action_coverage_trainval", "discount_04_share", "discount_06_share",
            "max_action_prob_abs_error", "inventory_identity_violations"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
