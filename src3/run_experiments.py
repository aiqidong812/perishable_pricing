"""One-shot test evaluation, negative controls, stability and decision.

`--version B` (default) runs the original frozen protocol on data B and writes
`experiments3/results/`. `--version C` runs the same pipeline on data C and
writes `experiments3/results/version_c/` with the version-C decision rules
frozen in `frozen_config_C.json` (see `reports3/version_c_protocol.md`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src3.data import (LABEL, NUM, build_matrices, config_for, csv_for, load,
                       results_dir_for, splits)
from src3.evaluate import bootstrap_pooled_day, group_summary, sku_leave_one_out
from src3.kernel import (KernelNW, LocalLinear, _block_key,
                         block_cv_bandwidth, predict_adaptive_block)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments3" / "results"
CFG = OUT / "frozen_config.json"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_digest():
    """Same digest as select_bandwidth.py writes into the frozen config."""
    return hashlib.sha256(b"".join(p.read_bytes()
                                   for p in sorted((ROOT / "src3").glob("*.py")))).hexdigest()


def report_code_drift(cfg):
    """The frozen code hash is a record, not a runtime gate (see deviations D4/D9)."""
    frozen = cfg.get("code_files_sha256")
    current = code_digest()
    same = frozen == current
    print(f"code hash: frozen={frozen} current={current} match={same}")
    if not same:
        print("code hash differs from the frozen record (recorded in deviations.md D4/D9/D11); "
              "prediction behaviour unchanged, evaluation is not blocked.")
    return {"frozen": frozen, "current": current, "match": same,
            "role": "record only; not a runtime gate"}


def row(model, df, pred, diag=None):
    s = group_summary(df, pred)
    s["model"] = model
    if diag is not None:
        s["fallback"] = int(diag["fallback"].sum())
        s["ess_median"] = float(np.median(diag["ess"]))
        s["wmax_max"] = float(np.max(diag["wmax"]))
    return s


def main(stage, version="B"):
    global OUT, CFG
    OUT = results_dir_for(version)
    CFG = config_for(version)
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "select":
        subprocess.run([sys.executable, str(ROOT / "src3" / "select_bandwidth.py"),
                        "--version", version], check=True)
        return
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    if stage == "drift":
        report_code_drift(cfg)
        return
    csv = csv_for(version)
    if sha(csv) != cfg["data"]["sha256"]:
        raise SystemExit(f"{version} data hash mismatch; refusing to evaluate")
    if stage in ("all", "test", "decision"):
        report_code_drift(cfg)
    d = load(csv)
    mc_seed = int(cfg.get("decision_rules", {}).get("mc_seed", 20250601))
    v = d[d.action_valid == 1].copy()
    tr, va, te = splits(v)
    Xtr, Xva, Xte, names = build_matrices(tr, va, te)
    cols = tuple(cfg["features"]["kernel_cols"])
    h_ll = float(cfg["ll"]["h"])

    nw = KernelNW(cfg["nw"]["h"], cols).fit(Xtr, tr[LABEL].values, tr)
    ll = LocalLinear(h_ll, cols).fit(Xtr, tr[LABEL].values, tr)
    pnw, dnw = nw.predict(Xte, te)
    pll, dll = ll.predict(Xte, te)

    te_out = te[["date", "store_id", "sku_id", "slot_id", "discount_rate", "action_valid", LABEL]].copy()
    te_out["pred_nw"] = pnw
    te_out["pred_ll"] = pll
    te_out["ess_nw"] = dnw["ess"]
    te_out["ess_ll"] = dll["ess"]
    te_out["fallback_nw"] = dnw["fallback"]
    te_out["fallback_ll"] = dll["fallback"]
    te_out.to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")

    res = pd.DataFrame([row("NW", te, pnw, dnw), row("LL", te, pll, dll)])
    res.to_csv(OUT / "main_results.csv", index=False, encoding="utf-8-sig")
    print(res[["model", "overall_MAE", "a04_MAE", "boundary_MAE", "interior_MAE", "a04_bias",
               "fallback", "ess_median"]].round(4).to_string(index=False))

    if stage in ("all", "test"):
        b4 = bootstrap_pooled_day(te, pll, pnw, "a04", n_boot=2000, seed=mc_seed, out_dir=OUT)
        bb = bootstrap_pooled_day(te, pll, pnw, "boundary", n_boot=2000, seed=mc_seed, out_dir=OUT)
        print("bootstrap 4-fold:", json.dumps(b4["ci95"]), "p=", b4["p_one_sided"])
        print("bootstrap boundary:", json.dumps(bb["ci95"]), "p=", bb["p_one_sided"])

    if stage in ("all", "stability"):
        hrows = []
        for mult in (0.8, 1.2):
            m = LocalLinear(h_ll * mult, cols).fit(Xtr, tr[LABEL].values, tr)
            p, dg = m.predict(Xte, te)
            r = row(f"LL_h{mult}", te, p, dg)
            r["h"] = h_ll * mult
            hrows.append(r)
        pd.DataFrame(hrows).to_csv(OUT / "stability_h.csv", index=False, encoding="utf-8-sig")

        loo = sku_leave_one_out(te, pll, pnw)
        loo.to_csv(OUT / "sku_loo.csv", index=False, encoding="utf-8-sig")
        print("SKU LOO:\n", loo.round(4).to_string(index=False))

        neg = []
        for k in (20, 50, 100):
            for mode in ("floor", "clip"):
                pte, dgte = predict_adaptive_block(Xtr, tr[LABEL].values, tr, cols,
                                                   h0=0.6, k=k, mode=mode, Xq=Xte, dfq=te)
                r = row(f"adaptive_{mode}{k}", te, pte, dgte)
                neg.append(r)
        pcv, dcv, chosen = block_cv_bandwidth(Xtr, tr[LABEL].values, tr, cols, Xq=Xte, dfq=te)
        neg.append(row("block_cv", te, pcv, dcv))
        negdf = pd.DataFrame(neg)
        negdf.to_csv(OUT / "negative_controls.csv", index=False, encoding="utf-8-sig")
        print(negdf[["model", "overall_MAE", "a04_MAE", "boundary_MAE", "interior_MAE"]].round(4).to_string(index=False))

    if stage in ("all", "permutation"):
        rng = np.random.default_rng(mc_seed)
        keys = _block_key(tr)
        ytr = tr[LABEL].values
        # D12: permute discount_rate by feature name (kernel_cols[1] is inventory_start)
        col = names.index("discount_rate")
        if col != int(cols[0]):
            raise SystemExit(f"discount_rate column {col} != kernel_cols[0] {cols[0]}")
        a04 = te["discount_rate"].values == 0.4
        yte = te[LABEL].values
        e_nw = np.abs(pnw - yte)
        e_ll = np.abs(pll - yte)
        obs_gain = float(e_nw[a04].mean() - e_ll[a04].mean())
        reps = []
        for b in range(200):
            Xp = Xtr.copy()
            for blk in np.unique(keys):
                m = keys == blk
                Xp[m, col] = rng.permutation(Xp[m, col])
            p1 = KernelNW(cfg["nw"]["h"], cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
            p2 = LocalLinear(h_ll, cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
            reps.append(float(np.abs(p1 - yte)[a04].mean() - np.abs(p2 - yte)[a04].mean()))
        reps = np.array(reps)
        pval = float((1 + np.sum(reps >= obs_gain)) / (1 + len(reps)))
        pd.DataFrame({"rep": np.arange(1, len(reps) + 1), "gain": reps}).to_csv(
            OUT / "permutation_discount.csv", index=False, encoding="utf-8-sig")
        (OUT / "permutation_discount.json").write_text(json.dumps(
            {"observed_gain": obs_gain, "p_one_sided": pval, "n_rep": int(len(reps)),
             "null_mean": float(reps.mean()), "null_q95": float(np.quantile(reps, 0.95)),
             "permuted_col": int(col), "permuted_feature": "discount_rate",
             "p_resolution": 1.0 / (1 + len(reps)),
             "permuted_column": {"name": "discount_rate", "index": int(col)}},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print("permutation p =", pval, "observed gain =", obs_gain)

    if stage == "decision":
        make_decision(cfg, version)


def make_decision(cfg, version="B"):
    res = pd.read_csv(OUT / "main_results.csv", encoding="utf-8-sig").set_index("model")
    b4 = json.loads((OUT / "bootstrap_a04.json").read_text(encoding="utf-8"))
    bb = json.loads((OUT / "bootstrap_boundary.json").read_text(encoding="utf-8"))
    hp = pd.read_csv(OUT / "stability_h.csv", encoding="utf-8-sig")
    loo = pd.read_csv(OUT / "sku_loo.csv", encoding="utf-8-sig")
    perm = json.loads((OUT / "permutation_discount.json").read_text(encoding="utf-8"))
    th = cfg["thresholds"]
    nw, ll = res.loc["NW"], res.loc["LL"]
    rel = float((nw.a04_MAE - ll.a04_MAE) / nw.a04_MAE)
    hchange = float(np.max(np.abs(hp.a04_MAE.values - ll.a04_MAE)))
    n_dir = int((loo.delta_all_other < 0).sum())
    n_eval = int(len(loo))  # SKUs with >= 1 a=0.4 test row (sku_leave_one_out skips empty SKUs)
    checks = {
        "four_fold_rel_reduction": {"value": rel, "threshold": th["four_fold_rel_reduction_min"], "pass": rel >= th["four_fold_rel_reduction_min"]},
        "bootstrap_ci_upper": {"value": b4["ci95"][1], "threshold": th["bootstrap_ci_upper_max"], "pass": b4["ci95"][1] < th["bootstrap_ci_upper_max"]},
        "four_fold_abs_bias": {"value": abs(float(ll.a04_bias)), "threshold": th["four_fold_abs_bias_max"], "pass": abs(float(ll.a04_bias)) <= th["four_fold_abs_bias_max"]},
        "five_six_mae_increase": {"value": float(ll.a56_MAE - nw.a56_MAE), "threshold": th["five_six_mae_increase_max"], "pass": (ll.a56_MAE - nw.a56_MAE) <= th["five_six_mae_increase_max"]},
        "interior_mae_increase": {"value": float(ll.interior_MAE - nw.interior_MAE), "threshold": th["interior_mae_increase_max"], "pass": (ll.interior_MAE - nw.interior_MAE) <= th["interior_mae_increase_max"]},
        "overall_mae_increase": {"value": float(ll.overall_MAE - nw.overall_MAE), "threshold": th["overall_mae_increase_max"], "pass": (ll.overall_MAE - nw.overall_MAE) <= th["overall_mae_increase_max"]},
        "h_perturb": {"value": hchange, "threshold": th["h_perturb_four_fold_change_max"], "pass": hchange <= th["h_perturb_four_fold_change_max"]},
        "sku_direction": {"value": n_dir, "threshold": th["sku_direction_min"],
                          "pass": n_eval >= th["sku_direction_min"] and n_dir >= th["sku_direction_min"],
                          "evaluable_skus": n_eval},
        "sku_max_worsen": {"value": float(loo.delta_all_other.max()), "threshold": th["sku_worsen_max"], "pass": float(loo.delta_all_other.max()) <= th["sku_worsen_max"]},
        "permutation_p": {"value": perm["p_one_sided"], "threshold": th["perm_p_max"], "pass": perm["p_one_sided"] < th["perm_p_max"]},
    }
    primary = [k for k in ("four_fold_rel_reduction", "bootstrap_ci_upper", "four_fold_abs_bias")]
    noninf = [k for k in ("five_six_mae_increase", "interior_mae_increase", "overall_mae_increase")]
    p_ok = all(checks[k]["pass"] for k in primary)
    n_ok = all(checks[k]["pass"] for k in noninf)
    stability_items = None
    if version == "B":
        # Original frozen implementation: all four stability checks must pass.
        stability = [k for k in ("h_perturb", "sku_direction", "sku_max_worsen", "permutation_p")]
        s_ok = all(checks[k]["pass"] for k in stability)
    else:
        # Version-C protocol (frozen in frozen_config_C.json): items 7/8/9, >= 2 of 3.
        stability_items = {
            "item7_h_perturb": bool(checks["h_perturb"]["pass"]),
            "item8_sku_loo": bool(checks["sku_direction"]["pass"] and checks["sku_max_worsen"]["pass"]),
            "item9_permutation_p": bool(checks["permutation_p"]["pass"]),
        }
        s_ok = sum(stability_items.values()) >= 2
    verdict = ("supported" if p_ok and n_ok and s_ok else
               "boundary_gain_with_interior_cost" if p_ok else "not_supported")
    out = {"verdict": verdict, "version": version, "primary_pass": p_ok, "noninferiority_pass": n_ok,
           "stability_pass": s_ok, "checks": checks,
           "bootstrap_a04": b4, "bootstrap_boundary": bb,
           "ll_h": cfg["ll"]["h"], "nw_h": cfg["nw"]["h"],
           "evaluable_skus": n_eval,
           "note": ("B test evaluated once after config freeze; negative results retained."
                    if version == "B" else
                    f"{version} test evaluated once after config freeze; stability = >=2 of 3 items; "
                    "SKU item counts SKUs with >=1 a=0.4 test row; negative results retained.")}
    if stability_items is not None:
        out["stability_items"] = stability_items
    (OUT / "decision.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=bool), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "primary": p_ok, "noninferiority": n_ok, "stability": s_ok},
                     ensure_ascii=False, indent=2))
    for k, v in checks.items():
        print(k, v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="test",
                    choices=["select", "test", "stability", "permutation", "decision", "drift", "all"])
    ap.add_argument("--version", default="B", choices=["B", "C"])
    a = ap.parse_args()
    main(a.stage, a.version)
