"""Run the Kernel FQE vs baselines OPE experiment on the exploration logs.

Protocol (see reports3/ope/protocol.md for the full write-up):

1. Hyperparameters (state bandwidth h_s, action kernel and bandwidth h_a,
   categorical kernel mode, ridge lambda; linear ridge lambda) are selected on
   the validation days (121-150) of the designated tuning log (seed 20250601)
   for each exploration rate and each target policy, using the validation
   Bellman-target MSE of models fitted on days 1-120.  The test days are never
   used for tuning.  The selected configuration is frozen and applied to every
   log seed at that exploration rate.
2. Final estimators for each log refit on train+val (days 1-150) with a scaler
   fitted on train+val only, and are evaluated once on test days 151-180
   (480 episodes = 30 days x 2 stores x 8 SKUs).
3. Ground truth V_sim(pi) is the mean total profit of 480 episodes over 200
   independent simulator replications (seeds 90001..90200) with separate RNG
   streams; it is a simulator benchmark, not real-store profit.

Outputs go to experiments3/results/ope/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src3.ope import episodes as ep  # noqa: E402
from src3.ope import features as ft  # noqa: E402
from src3.ope import fqe_engine as fe  # noqa: E402
from src3.ope import kernel_fqe as kf  # noqa: E402
from src3.ope import linear_fqe as lf  # noqa: E402
from src3.ope import ope_metrics as om  # noqa: E402
from src3.ope import policies as pol  # noqa: E402
from src3.ope import simulator as sim  # noqa: E402

OUT = sim.RESULTS_DIR
DEFAULT_SEEDS = list(range(20250601, 20250611))
DEFAULT_EPS = list(pol.EXPLORATION_RATES)
TARGET_POLICIES = list(pol.TARGET_POLICIES)
ESTIMATORS = ["kernel_fqe", "linear_fqe", "ips", "snips"]
TUNE_SEED = 20250601
KERNEL_SEED_BASE = 20250601
N_LANDMARKS = 200
N_BOOT = 500
N_TRUTH_SEEDS = 200
TRUTH_SEED_START = 90001


def kernel_grid() -> List[dict]:
    rows = []
    for cat in ("numeric", "indicator"):
        for ak in ("gaussian", "indicator"):
            for hs in (2.0, 4.0, 6.0):
                for lam in (0.3, 1.0):
                    if ak == "gaussian":
                        for ha in (0.1, 0.2):
                            rows.append(dict(cat_mode=cat, action_kernel=ak, h_a=ha,
                                             h_s=hs, lam=lam, n_landmarks=N_LANDMARKS))
                    else:
                        rows.append(dict(cat_mode=cat, action_kernel=ak, h_a=np.nan,
                                         h_s=hs, lam=lam, n_landmarks=N_LANDMARKS))
    return rows


LINEAR_GRID = [1e-4, 1e-3, 1e-2, 1e-1]


def cfg_from_row(row: dict) -> kf.KernelConfig:
    return kf.KernelConfig(
        h_s=float(row["h_s"]), action_kernel=str(row["action_kernel"]),
        h_a=float(row["h_a"]) if pd.notna(row["h_a"]) else 0.2,
        cat_mode=str(row["cat_mode"]), lam=float(row["lam"]),
        n_landmarks=int(row["n_landmarks"]),
    )


def load_features(eps: float, seed: int) -> pd.DataFrame:
    df = pd.read_csv(sim.log_path(float(eps), int(seed)), parse_dates=["date"])
    return ft.add_state_features(df)


def _tensors(d: pd.DataFrame) -> ep.EpisodeTensors:
    return ep.build_episode_tensors(d.reset_index(drop=True))


def _scale_fit(t: ep.EpisodeTensors) -> Tuple[ep.EpisodeTensors, np.ndarray, np.ndarray]:
    mean, std = ft.fit_scaler(t.S[t.valid])
    return t.with_state_scaled(mean, std), mean, std


def _scale_apply(t: ep.EpisodeTensors, mean: np.ndarray, std: np.ndarray) -> ep.EpisodeTensors:
    return t.with_state_scaled(mean, std)


def _run_fqe(d_fit: pd.DataFrame, d_test: pd.DataFrame, policy: str,
             model_factory) -> Tuple[np.ndarray, np.ndarray, float]:
    fit_t = _tensors(d_fit)
    test_t = _tensors(d_test)
    fit_ts, mean, std = _scale_fit(fit_t)
    test_ts = _scale_apply(test_t, mean, std)
    t0 = time.time()
    models, _ = fe.fit_fqe_backward(fit_ts, policy, model_factory)
    vals = fe.evaluate_fqe(test_ts, policy, models)
    elapsed = time.time() - t0
    return vals, test_ts.dates, elapsed


# ---------------------------------------------------------------------------
# 1. Ground truth
# ---------------------------------------------------------------------------

def build_ground_truth(n_truth: int, seed_start: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    sv_path = OUT / "ground_truth_seed_values.csv"
    if sv_path.exists():
        sv = pd.read_csv(sv_path)
        if (len(sv) >= n_truth * len(TARGET_POLICIES)
                and sv["mc_seed"].nunique() >= n_truth and set(TARGET_POLICIES) <= set(sv["policy"])):
            print(f"reuse existing ground truth ({sv['mc_seed'].nunique()} seeds)")
            return sv, summarize_truth(sv)
    t0 = time.time()
    sv = sim.ground_truth_table(tuple(TARGET_POLICIES), n_seeds=n_truth, seed_start=seed_start)
    sv.to_csv(sv_path, index=False)
    print(f"ground truth: {n_truth} seeds x {len(TARGET_POLICIES)} policies in {time.time()-t0:.1f}s")
    return sv, summarize_truth(sv)


def summarize_truth(sv: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import t as t_dist
    rows = []
    for policy, g in sv.groupby("policy", sort=False):
        x = g["profit"].to_numpy(float)
        n = len(x)
        mean = float(x.mean())
        se = float(x.std(ddof=1) / np.sqrt(n))
        crit = float(t_dist.ppf(0.975, n - 1))
        rows.append({
            "policy": policy, "n_seeds": n, "true_mean_profit": mean,
            "mc_se": se, "ci_low": mean - crit * se, "ci_high": mean + crit * se,
            "mean_per_episode": mean / float(g["n_episodes"].iloc[0]),
            "mc_sd": float(x.std(ddof=1)),
            "mean_revenue": float(g["revenue"].mean()),
            "mean_cogs": float(g["cogs"].mean()),
            "mean_waste_cost": float(g["waste_cost"].mean()),
            "mean_waste_rate": float(g["waste_rate"].mean()),
            "mean_stockout_rate": float(g["stockout_rate"].mean()),
            "mean_gross_margin": float(g["gross_margin"].mean()),
        })
    out = pd.DataFrame(rows).sort_values("true_mean_profit", ascending=False).reset_index(drop=True)
    out.to_csv(OUT / "ground_truth.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 2. Hyperparameter selection on the tuning log's validation days
# ---------------------------------------------------------------------------

def validation_search(eps_list: List[float], tune_seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    grid_rows = []
    for eps in eps_list:
        d = load_features(eps, tune_seed)
        d_tr = d[d["split"] == "train"]
        d_va = d[d["split"] == "val"]
        tr_t, mean, std = _scale_fit(_tensors(d_tr))
        va_t = _scale_apply(_tensors(d_va), mean, std)
        for policy in TARGET_POLICIES:
            for row in kernel_grid():
                cfg = cfg_from_row(row)
                t0 = time.time()
                mse, _ = fe.validation_bellman_mse(
                    tr_t, va_t, policy, kf.kernel_model_factory(cfg, base_seed=KERNEL_SEED_BASE)
                )
                grid_rows.append({
                    "exploration_rate": float(eps), "tune_seed": int(tune_seed),
                    "target_policy": policy, "estimator": "kernel_fqe",
                    **{k: row[k] for k in ("cat_mode", "action_kernel", "h_a", "h_s", "lam", "n_landmarks")},
                    "val_bellman_mse": float(mse), "fit_seconds": round(time.time() - t0, 3),
                })
            for lam_rel in LINEAR_GRID:
                lcfg = lf.LinearConfig(lam_rel=float(lam_rel))
                t0 = time.time()
                mse, _ = fe.validation_bellman_mse(
                    tr_t, va_t, policy, lf.linear_model_factory(lcfg)
                )
                grid_rows.append({
                    "exploration_rate": float(eps), "tune_seed": int(tune_seed),
                    "target_policy": policy, "estimator": "linear_fqe",
                    "cat_mode": "", "action_kernel": "", "h_a": np.nan,
                    "h_s": np.nan, "lam": float(lam_rel), "n_landmarks": np.nan,
                    "val_bellman_mse": float(mse), "fit_seconds": round(time.time() - t0, 3),
                })
            best = [r for r in grid_rows
                    if r["exploration_rate"] == float(eps) and r["target_policy"] == policy]
            print(f"validated eps={eps:.2f} policy={policy}: best="
                  f"{min(best, key=lambda r: r['val_bellman_mse'])['val_bellman_mse']:.2f}", flush=True)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUT / "validation_grid.csv", index=False)
    sel = (grid.sort_values(["estimator", "exploration_rate", "target_policy", "val_bellman_mse"])
           .groupby(["estimator", "exploration_rate", "target_policy"], as_index=False).first())
    sel.to_csv(OUT / "selected_hyperparams.csv", index=False)
    return grid, sel


def selected_config(sel: pd.DataFrame, estimator: str, eps: float, policy: str):
    row = sel[(sel["estimator"] == estimator) & (sel["exploration_rate"] == float(eps))
              & (sel["target_policy"] == policy)].iloc[0]
    if estimator == "kernel_fqe":
        return cfg_from_row(row.to_dict())
    return lf.LinearConfig(lam_rel=float(row["lam"]))


# ---------------------------------------------------------------------------
# 3. Evaluation over log seeds
# ---------------------------------------------------------------------------

def support_diagnostics(d_test: pd.DataFrame, policy: str, seen_trainval: set,
                        action_coverage_trainval: float) -> dict:
    inp = pol.row_policy_inputs(d_test)
    feas = pol.feasible_matrix(inp["list_price"], inp["unit_cost"])
    rule = pol.rule_indices(policy, **inp)
    valid = d_test["action_valid"].to_numpy(int) == 1
    action = d_test["action_index"].to_numpy(int)
    tp = pol.action_prob_at(rule[valid], action[valid], feas[valid], pol.TARGET_EPS)
    bp = d_test["action_prob"].to_numpy(float)[valid]
    seen = np.array([
        (str(sku), int(slot), int(r)) in seen_trainval
        for sku, slot, r in zip(
            d_test.loc[valid, "sku_id"].to_numpy(), d_test.loc[valid, "slot_id"].to_numpy(),
            rule[valid],
        )
    ])
    return {
        "rule_match_share_test": float(np.mean(rule[valid] == action[valid])),
        "target_prob_logged_min": float(np.min(tp)),
        "target_prob_logged_median": float(np.median(tp)),
        "share_target_prob_lt_0.05": float(np.mean(tp < 0.05)),
        "behavior_prob_logged_min": float(np.min(bp)),
        "behavior_prob_logged_median": float(np.median(bp)),
        "target_rule_action_seen_share": float(np.mean(seen)) if len(seen) else float("nan"),
        "action_coverage_behavior_trainval": float(action_coverage_trainval),
    }


def evaluate_logs(eps_list: List[float], seeds: List[int], sel: pd.DataFrame,
                  n_boot: int = N_BOOT) -> Tuple[pd.DataFrame, pd.DataFrame]:
    est_rows = []
    diag_rows = []
    manifest_path = sim.DATA_DIR / "ope_data_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    for eps in eps_list:
        for seed in seeds:
            d = load_features(eps, seed)
            d_fit = d[d["split"] != "test"]
            d_test = d[d["split"] == "test"].reset_index(drop=True)
            # seen (sku, slot, action) cells in train+val behavior log
            dv = d_fit[d_fit["action_valid"] == 1]
            seen_trainval = set(zip(dv["sku_id"].astype(str), dv["slot_id"].astype(int),
                                    dv["action_index"].astype(int)))
            if len(manifest):
                cov_row = manifest[(manifest["exploration_rate"] == float(eps)) & (manifest["seed"] == int(seed))]
                cov_tv = float(cov_row["action_coverage_trainval"].iloc[0]) if len(cov_row) else float("nan")
            else:
                cov_tv = float("nan")
            # importance sampling tables are policy-specific but share the log
            for policy in TARGET_POLICIES:
                # ---- kernel FQE ----
                cfg = selected_config(sel, "kernel_fqe", eps, policy)
                vals_k, dates, sec_k = _run_fqe(
                    d_fit, d_test, policy, kf.kernel_model_factory(cfg, base_seed=KERNEL_SEED_BASE)
                )
                k_boot = om.bootstrap_total_days(dates, vals_k, n_boot=n_boot, seed=7717)
                k_sum = om.bootstrap_summary(float(vals_k.sum()), k_boot)
                est_rows.append({
                    "exploration_rate": float(eps), "seed": int(seed), "target_policy": policy,
                    "estimator": "kernel_fqe", **k_sum, "runtime_s": round(sec_k, 3),
                    "ess": np.nan, "ess_frac": np.nan, "max_w": np.nan,
                })
                # ---- linear FQE ----
                lcfg = selected_config(sel, "linear_fqe", eps, policy)
                vals_l, dates_l, sec_l = _run_fqe(
                    d_fit, d_test, policy, lf.linear_model_factory(lcfg)
                )
                l_boot = om.bootstrap_total_days(dates_l, vals_l, n_boot=n_boot, seed=7717)
                l_sum = om.bootstrap_summary(float(vals_l.sum()), l_boot)
                est_rows.append({
                    "exploration_rate": float(eps), "seed": int(seed), "target_policy": policy,
                    "estimator": "linear_fqe", **l_sum, "runtime_s": round(sec_l, 3),
                    "ess": np.nan, "ess_frac": np.nan, "max_w": np.nan,
                })
                # ---- IPS / SNIPS ----
                t0 = time.time()
                tab = om.importance_episode_table(d_test, policy)
                pts = om.ips_snips_points(tab["w"], tab["G"])
                ips_boot = om.bootstrap_total_days(tab["dates"], tab["w"] * tab["G"],
                                                   n_boot=n_boot, seed=7717)
                snips_boot = om.bootstrap_snips_days(tab["dates"], tab["w"], tab["G"],
                                                     n_boot=n_boot, seed=7717)
                sec_i = time.time() - t0
                ips_sum = om.bootstrap_summary(pts["ips"], ips_boot)
                snips_sum = om.bootstrap_summary(pts["snips"], snips_boot)
                est_rows.append({
                    "exploration_rate": float(eps), "seed": int(seed), "target_policy": policy,
                    "estimator": "ips", **ips_sum, "runtime_s": round(sec_i, 3),
                    "ess": pts["ess"], "ess_frac": pts["ess_frac"], "max_w": pts["max_w"],
                })
                est_rows.append({
                    "exploration_rate": float(eps), "seed": int(seed), "target_policy": policy,
                    "estimator": "snips", **snips_sum, "runtime_s": round(sec_i, 3),
                    "ess": pts["ess"], "ess_frac": pts["ess_frac"], "max_w": pts["max_w"],
                })
                diag = support_diagnostics(d_test, policy, seen_trainval, cov_tv)
                diag.update({
                    "exploration_rate": float(eps), "seed": int(seed), "target_policy": policy,
                    "ips_sum_w": pts["sum_w"], "ips_median_w": pts["median_w"],
                    "ips_p95_w": pts["p95_w"], "ips_frac_w_gt_10": pts["frac_w_gt_10"],
                    "ips_frac_w_gt_100": pts["frac_w_gt_100"],
                })
                diag_rows.append(diag)
            print(f"evaluated eps={eps:.2f} seed={seed}", flush=True)
    est = pd.DataFrame(est_rows)
    diag_df = pd.DataFrame(diag_rows)
    est.to_csv(OUT / "estimates_long.csv", index=False)
    diag_df.to_csv(OUT / "support_diagnostics.csv", index=False)
    return est, diag_df


# ---------------------------------------------------------------------------
# 4. Metrics and ranking
# ---------------------------------------------------------------------------

def aggregate_metrics(est: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    tmap = dict(zip(truth["policy"], truth["true_mean_profit"]))
    rows = []
    for (eps, policy, estimator), g in est.groupby(
            ["exploration_rate", "target_policy", "estimator"], sort=True):
        tval = float(tmap[policy])
        m = om.error_metrics(g["estimate"].to_numpy(float), tval)
        ci_lo = g["ci_low"].to_numpy(float)
        ci_hi = g["ci_high"].to_numpy(float)
        rows.append({
            "exploration_rate": float(eps), "target_policy": policy, "estimator": estimator,
            "true_value": tval, **m,
            "coverage": float(np.mean((ci_lo <= tval) & (tval <= ci_hi))),
            "mean_ci_width": float(np.mean(ci_hi - ci_lo)),
            "mean_runtime_s": float(g["runtime_s"].mean()),
            "mean_ess": float(g["ess"].mean()) if g["ess"].notna().any() else np.nan,
            "median_ess": float(g["ess"].median()) if g["ess"].notna().any() else np.nan,
            "median_max_w": float(g["max_w"].median()) if g["max_w"].notna().any() else np.nan,
            "n_seeds": int(len(g)),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "metrics_by_setting.csv", index=False)
    return out


def ranking_analysis(est: pd.DataFrame, truth: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    order_true = list(truth.sort_values("true_mean_profit", ascending=False)["policy"])
    tmap = dict(zip(truth["policy"], truth["true_mean_profit"]))
    per_seed = []
    for (eps, seed, estimator), g in est.groupby(
            ["exploration_rate", "seed", "estimator"], sort=True):
        s = g.set_index("target_policy")["estimate"].reindex(TARGET_POLICIES)
        order_est = list(s.sort_values(ascending=False).index)
        rho = spearmanr([tmap[p] for p in TARGET_POLICIES], s.to_numpy(float)).statistic
        per_seed.append({
            "exploration_rate": float(eps), "seed": int(seed), "estimator": estimator,
            "estimated_order": ">".join(order_est), "true_order": ">".join(order_true),
            "top1_correct": bool(order_est[0] == order_true[0]),
            "exact_order_correct": bool(order_est == order_true),
            "spearman": float(rho) if np.isfinite(rho) else np.nan,
            "est_fixed_09": float(s["fixed_09"]), "est_time_rule": float(s["time_rule"]),
            "est_dynamic": float(s["dynamic"]),
        })
    ps = pd.DataFrame(per_seed)
    ps.to_csv(OUT / "ranking_by_seed.csv", index=False)
    agg = (ps.groupby(["estimator", "exploration_rate"])[
        ["top1_correct", "exact_order_correct", "spearman"]].mean().reset_index()
        .rename(columns={"top1_correct": "top1_accuracy", "exact_order_correct": "exact_order_accuracy"}))
    overall = (ps.groupby("estimator")[["top1_correct", "exact_order_correct", "spearman"]]
               .mean().reset_index()
               .rename(columns={"top1_correct": "top1_accuracy",
                                "exact_order_correct": "exact_order_accuracy"}))
    overall["exploration_rate"] = np.nan
    agg = pd.concat([agg, overall], ignore_index=True)
    agg.to_csv(OUT / "ranking_accuracy.csv", index=False)
    return agg, ps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", nargs="+", type=float, default=DEFAULT_EPS)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--tune-seed", type=int, default=TUNE_SEED)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--truth-seeds", type=int, default=N_TRUTH_SEEDS)
    ap.add_argument("--truth-seed-start", type=int, default=TRUTH_SEED_START)
    ap.add_argument("--reuse-validation", action="store_true",
                    help="reuse selected_hyperparams.csv if present")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    eps_list = [float(e) for e in args.eps]
    seeds = [int(s) for s in args.seeds]

    # Ground truth
    sv, truth = build_ground_truth(args.truth_seeds, args.truth_seed_start)
    print(truth[["policy", "true_mean_profit", "mc_se"]].round(1).to_string(index=False))

    # Validation search / selection
    sel_path = OUT / "selected_hyperparams.csv"
    if args.reuse_validation and sel_path.exists():
        sel = pd.read_csv(sel_path)
        print("reused selected_hyperparams.csv")
    else:
        _, sel = validation_search(eps_list, args.tune_seed)
    print("\nselected hyperparameters:")
    print(sel[["estimator", "exploration_rate", "target_policy", "cat_mode", "action_kernel",
               "h_a", "h_s", "lam", "val_bellman_mse"]].round(4).to_string(index=False))

    # Evaluation
    est, diag = evaluate_logs(eps_list, seeds, sel, n_boot=args.n_boot)
    metrics = aggregate_metrics(est, truth)
    rank_agg, _ = ranking_analysis(est, truth)
    print("\nmetrics by setting:")
    print(metrics[["exploration_rate", "target_policy", "estimator", "true_value",
                   "mean_estimate", "bias", "mae", "rmse", "variance", "coverage"]]
          .round(1).to_string(index=False))
    print("\nranking accuracy:")
    print(rank_agg.round(3).to_string(index=False))

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        commit = None
    config = {
        "git_commit": commit,
        "policy_version": pol.POLICY_VERSION,
        "exploration_rates": eps_list,
        "log_seeds": seeds,
        "tune_seed": int(args.tune_seed),
        "target_policies": TARGET_POLICIES,
        "estimators": ESTIMATORS,
        "kernel_grid": kernel_grid(),
        "linear_grid": LINEAR_GRID,
        "selected_hyperparams": sel.to_dict(orient="records"),
        "n_landmarks": N_LANDMARKS,
        "kernel_seed_base": KERNEL_SEED_BASE,
        "n_boot": int(args.n_boot),
        "truth_mc_seeds": int(args.truth_seeds),
        "truth_seed_start": int(args.truth_seed_start),
        "split": {"train_days": 120, "val_days": 30, "test_days": 30},
        "final_fit_days": "train+val (1-150), scaler fitted on train+val only",
        "validation_score": "mean squared one-step Bellman target error on validation days "
                            "(models fitted on train days of the tuning log seed 20250601)",
        "evaluation_unit": "480 test episodes (30 days x 2 stores x 8 SKUs); estimate = total profit",
        "bootstrap": "day-cluster resampling of the 30 test dates, 95% percentile interval",
        "ground_truth_definition": "expected total profit over 480 episodes under the simulator DGP, "
                                   "independent replay with fresh RNG streams",
        "ips": {"weight": "product over valid slots of pi_target(a|s)/pi_behavior(a|s)",
                "clipping": "none"},
        "notes": [
            "Hyperparameters are selected once per (exploration rate, target policy) on the "
            "tuning log and frozen across seeds; test days never enter tuning.",
            "Kernel FQE / Linear FQE fit on train+val and are evaluated on test episodes.",
            "Ground truth is a simulator benchmark, not real-store profit.",
        ],
    }
    (OUT / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
