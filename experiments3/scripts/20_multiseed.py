"""Multi-seed replication of the frozen assignment-3 protocol.

Each seed regenerates the whole simulated log with the same data-generating
process, behaviour policy, calendar and split rule (`src3/simulate_multiseed.py`),
then re-runs the frozen protocol end to end:

    validation-only bandwidth selection -> one-shot test evaluation
    -> day-cluster pooled bootstrap -> h stability / SKU leave-one-out
    -> discount permutation -> decision against the frozen thresholds

Every seed is judged by the thresholds already frozen in
`experiments3/results/frozen_config.json`; nothing in that file, in the other
frozen B outputs, or in the existing `src3/*.py` modules is modified.

Outputs
-------
`data/processed/multiseed/log_seed<seed>.csv`
`experiments3/results/multiseed/seed<seed>/*`      per-seed protocol outputs
`experiments3/results/multiseed/summary.csv`       one row per seed
`experiments3/results/multiseed/pooled_new/*`      pooled over the new seeds
`experiments3/results/multiseed/pooled_all/*`      pooled over all seeds incl. B
`experiments3/results/multiseed/pass_rate.json`    verdict counts

Usage (from the repository root)
--------------------------------
    python experiments3/scripts/20_multiseed.py                      # default seed list
    python experiments3/scripts/20_multiseed.py --seeds 20250601     # fidelity check only
    python experiments3/scripts/20_multiseed.py --skip-permutation   # faster, weaker verdict
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src3.data import LABEL, NUM, build_matrices, load, splits  # noqa: E402
from src3.evaluate import bootstrap_pooled_day, group_summary, sku_leave_one_out  # noqa: E402
from src3.kernel import KernelNW, LocalLinear, _block_key  # noqa: E402

RESULTS = ROOT / "experiments3" / "results"
MS = RESULTS / "multiseed"
DATA_MS = ROOT / "data" / "processed" / "multiseed"
FROZEN = RESULTS / "frozen_config.json"
B_SEED = 20250601
B_CSV = ROOT / "data" / "processed" / f"bakery_pricing_log_seed{B_SEED}.csv"

# mirrors src3/select_bandwidth.py (that module runs on import, so it cannot be imported)
H_GRID = [0.8, 1.0, 1.2, 1.5]
KEY = ["date", "store_id", "sku_id", "slot_id"]
CALENDAR = ("2024-03-01", "2024-08-27")
SPLIT_COUNTS = {"train": 13440, "val": 3360, "test": 3360}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hash() -> str:
    """Same recipe as select_bandwidth.py: sha256 over sorted src3/*.py."""
    return hashlib.sha256(b"".join(p.read_bytes()
                                   for p in sorted((ROOT / "src3").glob("*.py")))).hexdigest()


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def ensure_data(seed: int, force: bool = False) -> Path:
    csv = DATA_MS / f"log_seed{seed}.csv"
    if csv.exists() and not force:
        return csv
    DATA_MS.mkdir(parents=True, exist_ok=True)
    MS.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "src3" / "simulate_multiseed.py"), str(seed)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return csv


def validate(csv: Path, seed: int, out: Path) -> dict:
    """Same invariants as the protocol's replication checks (P1.4.2)."""
    d = pd.read_csv(csv, encoding="utf-8-sig")
    v = d[d.action_valid == 1]
    prod = int(d.groupby(["date", "store_id", "sku_id"]).inventory_start.first().sum())
    prof = {
        "seed": seed,
        "path": str(csv.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha(csv),
        "rows": int(len(d)), "columns": int(d.shape[1]),
        "missing_cells": int(d.isna().sum().sum()),
        "duplicate_keys": int(d.duplicated(KEY).sum()),
        "rows_per_group_min": int(d.groupby(["date", "store_id", "sku_id"]).size().min()),
        "rows_per_group_max": int(d.groupby(["date", "store_id", "sku_id"]).size().max()),
        "split_counts": {k: int(x) for k, x in d.split.value_counts().items()},
        "valid_rows_by_split": {k: int(x) for k, x in v.split.value_counts().items()},
        "date_min": str(d.date.min()), "date_max": str(d.date.max()),
        "units_produced": prod,
        "units_sold": int(d.units_sold.sum()),
        "units_waste": int(d.waste_units.sum()),
        "discount_share_valid": {str(k): round(float(x), 5) for k, x in
                                 v.discount_rate.value_counts(normalize=True).sort_index().items()},
    }
    checks = {
        "rows_20160": prof["rows"] == 20160,
        "columns_38": prof["columns"] == 38,
        "no_missing": prof["missing_cells"] == 0,
        "no_duplicate_keys": prof["duplicate_keys"] == 0,
        "seven_rows_per_group": prof["rows_per_group_min"] == 7 and prof["rows_per_group_max"] == 7,
        "split_13440_3360_3360": prof["split_counts"] == SPLIT_COUNTS,
        "accounting_zero": prod - prof["units_sold"] - prof["units_waste"] == 0,
        "same_calendar": (prof["date_min"], prof["date_max"]) == CALENDAR,
    }
    prof["checks"] = checks
    prof["all_checks_pass"] = all(checks.values())
    (out / "manifest.json").write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
    if not prof["all_checks_pass"]:
        raise SystemExit(f"seed {seed}: data validation failed, see {out / 'manifest.json'}")
    return prof


# --------------------------------------------------------------------------
# protocol pieces (mirrors src3/select_bandwidth.py and src3/run_experiments.py)
# --------------------------------------------------------------------------
def sel_row(model: str, h: float, df: pd.DataFrame, pred: np.ndarray, diag: dict) -> dict:
    err = np.abs(pred - df[LABEL].values)
    a = df["discount_rate"].values
    out = {"overall": float(err.mean()), "n": int(len(df))}
    for name, m in [("a04", a == 0.4), ("a05", a == 0.5), ("a06", a == 0.6),
                    ("a56", np.isin(a, [0.5, 0.6])), ("boundary", a <= 0.5), ("interior", a >= 0.7)]:
        out[name] = float(err[m].mean()) if m.any() else float("nan")
        out[f"n_{name}"] = int(m.sum())
    out["bias_a04"] = (float((pred[a == 0.4] - df.loc[a == 0.4, LABEL].values).mean())
                       if (a == 0.4).any() else float("nan"))
    out.update({"model": model, "h": h, "fallback": int(diag["fallback"].sum()),
                "ess_med": float(np.median(diag["ess"]))})
    return out


def res_row(model: str, df: pd.DataFrame, pred: np.ndarray, diag: dict) -> dict:
    s = group_summary(df, pred)
    s["model"] = model
    s["fallback"] = int(diag["fallback"].sum())
    s["ess_median"] = float(np.median(diag["ess"]))
    s["wmax_max"] = float(np.max(diag["wmax"]))
    return s


def make_decision(cfg: dict, out: Path, perm_done: bool) -> dict:
    """Copy of src3/run_experiments.make_decision, reading from `out` instead of the
    frozen results directory. Thresholds come from the frozen B config."""
    res = pd.read_csv(out / "main_results.csv", encoding="utf-8-sig").set_index("model")
    b4 = json.loads((out / "bootstrap_a04.json").read_text(encoding="utf-8"))
    bb = json.loads((out / "bootstrap_boundary.json").read_text(encoding="utf-8"))
    hp = pd.read_csv(out / "stability_h.csv", encoding="utf-8-sig")
    loo = pd.read_csv(out / "sku_loo.csv", encoding="utf-8-sig")
    th = cfg["thresholds"]
    nw, ll = res.loc["NW"], res.loc["LL"]
    rel = float((nw.a04_MAE - ll.a04_MAE) / nw.a04_MAE)
    hchange = float(np.max(np.abs(hp.a04_MAE.values - ll.a04_MAE)))
    n_dir = int((loo.delta_all_other < 0).sum()) if len(loo) else 0
    worst = float(loo.delta_all_other.max()) if len(loo) else float("nan")
    checks = {
        "four_fold_rel_reduction": {"value": rel, "threshold": th["four_fold_rel_reduction_min"],
                                    "pass": rel >= th["four_fold_rel_reduction_min"]},
        "bootstrap_ci_upper": {"value": b4["ci95"][1], "threshold": th["bootstrap_ci_upper_max"],
                               "pass": b4["ci95"][1] < th["bootstrap_ci_upper_max"]},
        "four_fold_abs_bias": {"value": abs(float(ll.a04_bias)), "threshold": th["four_fold_abs_bias_max"],
                               "pass": abs(float(ll.a04_bias)) <= th["four_fold_abs_bias_max"]},
        "five_six_mae_increase": {"value": float(ll.a56_MAE - nw.a56_MAE), "threshold": th["five_six_mae_increase_max"],
                                  "pass": (ll.a56_MAE - nw.a56_MAE) <= th["five_six_mae_increase_max"]},
        "interior_mae_increase": {"value": float(ll.interior_MAE - nw.interior_MAE), "threshold": th["interior_mae_increase_max"],
                                  "pass": (ll.interior_MAE - nw.interior_MAE) <= th["interior_mae_increase_max"]},
        "overall_mae_increase": {"value": float(ll.overall_MAE - nw.overall_MAE), "threshold": th["overall_mae_increase_max"],
                                 "pass": (ll.overall_MAE - nw.overall_MAE) <= th["overall_mae_increase_max"]},
        "h_perturb": {"value": hchange, "threshold": th["h_perturb_four_fold_change_max"],
                      "pass": hchange <= th["h_perturb_four_fold_change_max"]},
        "sku_direction": {"value": n_dir, "threshold": th["sku_direction_min"],
                          "pass": n_dir >= th["sku_direction_min"]},
        "sku_max_worsen": {"value": worst, "threshold": th["sku_worsen_max"],
                           "pass": bool(worst <= th["sku_worsen_max"]) if len(loo) else False},
    }
    if perm_done:
        perm = json.loads((out / "permutation_discount.json").read_text(encoding="utf-8"))
        checks["permutation_p"] = {"value": perm["p_one_sided"], "threshold": th["perm_p_max"],
                                   "pass": perm["p_one_sided"] < th["perm_p_max"]}
    primary = ["four_fold_rel_reduction", "bootstrap_ci_upper", "four_fold_abs_bias"]
    noninf = ["five_six_mae_increase", "interior_mae_increase", "overall_mae_increase"]
    stability = ["h_perturb", "sku_direction", "sku_max_worsen"] + (["permutation_p"] if perm_done else [])
    p_ok = all(checks[k]["pass"] for k in primary)
    n_ok = all(checks[k]["pass"] for k in noninf)
    s_ok = all(checks[k]["pass"] for k in stability)
    verdict = ("supported" if p_ok and n_ok and s_ok else
               "boundary_gain_with_interior_cost" if p_ok else "not_supported")
    out_d = {"verdict": verdict, "primary_pass": p_ok, "noninferiority_pass": n_ok,
             "stability_pass": s_ok, "permutation_evaluated": perm_done, "checks": checks,
             "bootstrap_a04": b4, "bootstrap_boundary": bb,
             "ll_h": cfg["ll"]["h"], "nw_h": cfg["nw"]["h"],
             "note": ("multi-seed replication of the frozen protocol; thresholds copied from "
                      "experiments3/results/frozen_config.json; test evaluated once per seed")}
    (out / "decision.json").write_text(json.dumps(out_d, ensure_ascii=False, indent=2, default=bool),
                                       encoding="utf-8")
    return out_d


# --------------------------------------------------------------------------
# one seed
# --------------------------------------------------------------------------
def run_seed(seed: int, frozen: dict, n_boot: int, do_perm: bool, force: bool) -> dict:
    out = MS / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    csv = ensure_data(seed, force)
    validate(csv, seed, out)

    d = load(csv)
    v = d[d.action_valid == 1].copy()
    tr, va, te = splits(v)
    Xtr, Xva, Xte, names = build_matrices(tr, va, te)
    num_off = Xtr.shape[1] - len(NUM)
    cols = (num_off + 1, num_off + 2)
    nw_h = float(frozen["nw"]["h"])

    # ---- 1. validation-only bandwidth selection -------------------------------
    rows = []
    nw = KernelNW(nw_h, cols).fit(Xtr, tr[LABEL].values, tr)
    p, dg = nw.predict(Xva, va)
    rows.append(sel_row("NW", nw_h, va, p, dg))
    for h in H_GRID:
        ll = LocalLinear(h, cols).fit(Xtr, tr[LABEL].values, tr)
        p, dg = ll.predict(Xva, va)
        rows.append(sel_row("LL", h, va, p, dg))
    sel = pd.DataFrame(rows)
    sel.to_csv(out / "selection.csv", index=False, encoding="utf-8-sig")
    best = sel[sel.model == "LL"].sort_values(["boundary", "overall"]).iloc[0]
    h_ll = float(best.h)

    cfg = {
        "data": {"path": str(csv.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(csv)},
        "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "features": {"n_features": int(Xtr.shape[1]), "kernel_cols": list(cols)},
        "nw": {"h": nw_h},
        "ll": {"h": h_ll, "lambda_rel": frozen["ll"]["lambda_rel"],
               "ridge_on_slopes_only": frozen["ll"]["ridge_on_slopes_only"]},
        "thresholds": frozen["thresholds"],
        "seed": seed,
        "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                      text=True, cwd=ROOT).stdout.strip(),
        "code_files_sha256": code_hash(),
        "frozen_code_files_sha256": frozen.get("code_files_sha256"),
        "selection_rule": "min validation boundary MAE (a<=0.5); tie -> min overall MAE",
    }
    (out / "frozen_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 2. one-shot test evaluation ------------------------------------------
    nw = KernelNW(nw_h, cols).fit(Xtr, tr[LABEL].values, tr)
    ll = LocalLinear(h_ll, cols).fit(Xtr, tr[LABEL].values, tr)
    pnw, dnw = nw.predict(Xte, te)
    pll, dll = ll.predict(Xte, te)

    te_out = te[["date", "store_id", "sku_id", "slot_id", "discount_rate", "action_valid", LABEL]].copy()
    te_out.insert(0, "seed", seed)
    te_out["pred_nw"] = pnw
    te_out["pred_ll"] = pll
    te_out["ess_nw"] = dnw["ess"]
    te_out["ess_ll"] = dll["ess"]
    te_out["fallback_nw"] = dnw["fallback"]
    te_out["fallback_ll"] = dll["fallback"]
    te_out.to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")

    res = pd.DataFrame([res_row("NW", te, pnw, dnw), res_row("LL", te, pll, dll)])
    res.to_csv(out / "main_results.csv", index=False, encoding="utf-8-sig")

    # ---- 3. day-cluster pooled bootstrap ---------------------------------------
    b4 = bootstrap_pooled_day(te, pll, pnw, "a04", n_boot=n_boot, seed=seed, out_dir=out)
    bb = bootstrap_pooled_day(te, pll, pnw, "boundary", n_boot=n_boot, seed=seed, out_dir=out)

    # ---- 4. stability, SKU leave-one-out, permutation --------------------------
    hrows = []
    for mult in (0.8, 1.2):
        m = LocalLinear(h_ll * mult, cols).fit(Xtr, tr[LABEL].values, tr)
        p, dg = m.predict(Xte, te)
        r = res_row(f"LL_h{mult}", te, p, dg)
        r["h"] = h_ll * mult
        hrows.append(r)
    pd.DataFrame(hrows).to_csv(out / "stability_h.csv", index=False, encoding="utf-8-sig")

    loo = sku_leave_one_out(te, pll, pnw)
    loo.to_csv(out / "sku_loo.csv", index=False, encoding="utf-8-sig")

    if do_perm:
        rng = np.random.default_rng(seed)
        keys = _block_key(tr)
        ytr = tr[LABEL].values
        # D12: permute discount_rate by feature name (kernel_cols[1] is inventory_start)
        col = names.index("discount_rate")
        if col != int(cols[0]):
            raise SystemExit(f"discount_rate column {col} != kernel_cols[0] {cols[0]}")
        a04 = te["discount_rate"].values == 0.4
        yte = te[LABEL].values
        obs_gain = float(np.abs(pnw - yte)[a04].mean() - np.abs(pll - yte)[a04].mean())
        reps = []
        for _ in range(200):
            Xp = Xtr.copy()
            for blk in np.unique(keys):
                m = keys == blk
                Xp[m, col] = rng.permutation(Xp[m, col])
            p1 = KernelNW(nw_h, cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
            p2 = LocalLinear(h_ll, cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
            reps.append(float(np.abs(p1 - yte)[a04].mean() - np.abs(p2 - yte)[a04].mean()))
        reps = np.array(reps)
        pval = float((1 + np.sum(reps >= obs_gain)) / (1 + len(reps)))
        pd.DataFrame({"rep": np.arange(1, len(reps) + 1), "gain": reps}).to_csv(
            out / "permutation_discount.csv", index=False, encoding="utf-8-sig")
        (out / "permutation_discount.json").write_text(json.dumps(
            {"observed_gain": obs_gain, "p_one_sided": pval, "n_rep": int(len(reps)),
             "null_mean": float(reps.mean()), "null_q95": float(np.quantile(reps, 0.95)),
             "permuted_column": {"name": "discount_rate", "index": int(col)}},
            ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 5. decision -----------------------------------------------------------
    dec = make_decision(cfg, out, do_perm)
    nw_r, ll_r = res.set_index("model").loc["NW"], res.set_index("model").loc["LL"]
    rec = {
        "seed": seed, "is_B": seed == B_SEED,
        "n_test": int(len(te)), "n_a04": int(nw_r.n_a04), "n_days_a04": int(b4["observed"]["n_days"]),
        "n_boundary": int(nw_r.n_boundary), "h_ll": h_ll,
        "nw_a04_MAE": float(nw_r.a04_MAE), "ll_a04_MAE": float(ll_r.a04_MAE),
        "delta_a04": float(b4["observed"]["delta"]),
        "rel_reduction": dec["checks"]["four_fold_rel_reduction"]["value"],
        "ci95_lo": float(b4["ci95"][0]), "ci95_hi": float(b4["ci95"][1]),
        "p_one_sided": float(b4["p_one_sided"]),
        "ll_a04_bias": float(ll_r.a04_bias), "nw_a04_bias": float(nw_r.a04_bias),
        "boundary_delta": float(bb["observed"]["delta"]),
        "a56_increase": dec["checks"]["five_six_mae_increase"]["value"],
        "interior_increase": dec["checks"]["interior_mae_increase"]["value"],
        "overall_increase": dec["checks"]["overall_mae_increase"]["value"],
        "h_perturb": dec["checks"]["h_perturb"]["value"],
        "sku_direction": dec["checks"]["sku_direction"]["value"],
        "sku_max_worsen": dec["checks"]["sku_max_worsen"]["value"],
        "perm_p": dec["checks"].get("permutation_p", {}).get("value", float("nan")),
        "verdict": dec["verdict"], "primary_pass": dec["primary_pass"],
        "noninferiority_pass": dec["noninferiority_pass"], "stability_pass": dec["stability_pass"],
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[seed {seed}] h_ll={h_ll} n_a04={rec['n_a04']} days={rec['n_days_a04']} "
          f"delta={rec['delta_a04']:+.4f} rel={rec['rel_reduction']*100:.2f}% "
          f"CI=[{rec['ci95_lo']:+.3f},{rec['ci95_hi']:+.3f}] verdict={rec['verdict']} "
          f"({rec['seconds']}s)", flush=True)
    return rec


# --------------------------------------------------------------------------
# pooling across seeds
# --------------------------------------------------------------------------
def pooled(seed_dirs: list[Path], tag: str, n_boot: int) -> dict:
    out = MS / tag
    out.mkdir(parents=True, exist_ok=True)
    frames, pll, pnw = [], [], []
    for sd in seed_dirs:
        t = pd.read_csv(sd / "test_predictions.csv", encoding="utf-8-sig")
        t["date"] = t["seed"].astype(str) + "_" + t["date"].astype(str)
        frames.append(t)
        pll.append(t["pred_ll"].values)
        pnw.append(t["pred_nw"].values)
    df = pd.concat(frames, ignore_index=True)
    pll, pnw = np.concatenate(pll), np.concatenate(pnw)
    res = {"tag": tag, "seeds": [int(s.name.replace("seed", "")) for s in seed_dirs],
           "n_test_rows": int(len(df))}
    for subset in ("a04", "boundary"):
        r = bootstrap_pooled_day(df, pll, pnw, subset, n_boot=n_boot, seed=B_SEED, out_dir=out)
        res[subset] = r
    if "observed" in res["a04"]:
        d = res["a04"]["observed"]
        res["rel_reduction"] = float(-d["delta"] / d["mae_nw"])
    (out / "pooled.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in
                                                [B_SEED] + list(range(B_SEED + 1, B_SEED + 10))))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-permutation", action="store_true")
    ap.add_argument("--force", action="store_true", help="regenerate existing seed CSVs")
    a = ap.parse_args()

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    MS.mkdir(parents=True, exist_ok=True)

    recs = [run_seed(s, frozen, a.n_boot, not a.skip_permutation, a.force) for s in seeds]
    summary = pd.DataFrame(recs)
    summary.to_csv(MS / "summary.csv", index=False, encoding="utf-8-sig")

    new_dirs = [MS / f"seed{s}" for s in seeds if s != B_SEED]
    all_dirs = [MS / f"seed{s}" for s in seeds]
    pooled_new = pooled(new_dirs, "pooled_new", a.n_boot) if len(new_dirs) > 1 else None
    pooled_all = pooled(all_dirs, "pooled_all", a.n_boot) if len(all_dirs) > 1 else None

    check_names: list[str] = []
    for s in seeds:
        for c in json.loads((MS / f"seed{s}" / "decision.json").read_text(encoding="utf-8"))["checks"]:
            if c not in check_names:
                check_names.append(c)
    rate = {
        "seeds": seeds,
        "verdict_counts": {k: int(v) for k, v in summary.verdict.value_counts().items()},
        "primary_pass_count": int(summary.primary_pass.sum()),
        "noninferiority_pass_count": int(summary.noninferiority_pass.sum()),
        "stability_pass_count": int(summary.stability_pass.sum()),
        "check_pass_counts": {c: int(sum(
            json.loads((MS / f"seed{s}" / "decision.json").read_text(encoding="utf-8"))["checks"][c]["pass"]
            for s in seeds
            if c in json.loads((MS / f"seed{s}" / "decision.json").read_text(encoding="utf-8"))["checks"]))
            for c in check_names},
        "pooled_new": pooled_new, "pooled_all": pooled_all,
    }
    (MS / "pass_rate.json").write_text(json.dumps(rate, ensure_ascii=False, indent=2, default=bool),
                                       encoding="utf-8")
    print("\n== summary ==")
    print(summary[["seed", "is_B", "n_a04", "n_days_a04", "h_ll", "delta_a04", "rel_reduction",
                   "ci95_lo", "ci95_hi", "verdict"]].round(4).to_string(index=False))
    print("\nverdict counts:", rate["verdict_counts"])


if __name__ == "__main__":
    main()
