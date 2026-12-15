"""Fixed-bandwidth replication: separate the local-linear term from selection noise.

The multi-seed run (`20_multiseed.py`) showed that the per-seed bandwidth chosen on
each seed's own validation set ranges over 0.8 / 1.2 / 1.5, and that the two seeds
which selected 0.8 are exactly the two where LL collapses (-32%). This script removes
that source of variation: every seed is evaluated with the same bandwidth, so the
NW-vs-LL difference reflects the local-linear term alone.

For each seed and each h in the protocol's validation grid {0.8, 1.0, 1.2, 1.5} it
evaluates LL against NW (fixed h=0.6) on that seed's test set, plus an h-averaged
prediction (mean of the four LL predictions per row). h = 1.2 is additionally run
through the full frozen decision, because 1.2 is the bandwidth selected on B's
validation set.

EXPLORATORY. This is a post-hoc diagnostic in the sense of `reports3/deviations.md` D5:
it does not change the frozen configuration, does not re-select any parameter on a
test set, and must not be used to rewrite the B verdict.

Outputs (all under `experiments3/results/multiseed/fixed_h/`)
-------------------------------------------------------------
`seed<seed>/test_predictions.csv`   per-row NW and LL predictions for every h
`seed<seed>/main_results.csv`       NW vs LL at the primary h = 1.2
`seed<seed>/decision.json`          frozen-threshold verdict at h = 1.2
`summary_by_h.csv`                  seed x h metrics
`pooled_by_h.csv` / `pooled_by_h.json`  pooled across seeds, per h
`pass_rate_fixed_h.json`            verdict counts at h = 1.2

Usage (from the repository root)
--------------------------------
    python experiments3/scripts/21_fixed_bandwidth.py
    python experiments3/scripts/21_fixed_bandwidth.py --skip-permutation
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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

_spec = importlib.util.spec_from_file_location(
    "multiseed20", ROOT / "experiments3" / "scripts" / "20_multiseed.py")
_ms20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ms20)
make_decision = _ms20.make_decision          # identical decision logic, no copy
sha = _ms20.sha
code_hash = _ms20.code_hash

MS = ROOT / "experiments3" / "results" / "multiseed"
FH = MS / "fixed_h"
DATA_MS = ROOT / "data" / "processed" / "multiseed"
FROZEN = ROOT / "experiments3" / "results" / "frozen_config.json"
B_SEED = 20250601
H_GRID = [0.8, 1.0, 1.2, 1.5]
H_PRIMARY = 1.2          # the bandwidth B's validation set selected
NW_H = 0.6


def metrics_row(model: str, h: float, df: pd.DataFrame, pred: np.ndarray) -> dict:
    s = group_summary(df, pred)
    s["model"] = model
    s["h"] = h
    return s


def run_seed(seed: int, frozen: dict, n_boot: int, do_perm: bool) -> tuple[list[dict], dict]:
    out = FH / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    csv = DATA_MS / f"log_seed{seed}.csv"
    if not csv.exists():
        raise SystemExit(f"missing {csv}; run 20_multiseed.py first")
    d = load(csv)
    v = d[d.action_valid == 1].copy()
    tr, va, te = splits(v)
    Xtr, Xva, Xte, names = build_matrices(tr, va, te)
    num_off = Xtr.shape[1] - len(NUM)
    cols = (num_off + 1, num_off + 2)

    nw = KernelNW(NW_H, cols).fit(Xtr, tr[LABEL].values, tr)
    pnw, dnw = nw.predict(Xte, te)

    preds: dict[float, np.ndarray] = {}
    diags: dict[float, dict] = {}
    for h in H_GRID:
        ll = LocalLinear(h, cols).fit(Xtr, tr[LABEL].values, tr)
        p, dg = ll.predict(Xte, te)
        preds[h] = p
        diags[h] = dg
    preds["havg"] = np.mean([preds[h] for h in H_GRID], axis=0)

    # ---- per-h metrics + bootstrap on the 4-fold subset ------------------------
    rows, boots = [], {}
    for key in H_GRID + ["havg"]:
        h = key if key == "havg" else float(key)
        s = metrics_row("LL" if key != "havg" else "LL_havg", h, te, preds[key])
        s["seed"] = seed
        b = bootstrap_pooled_day(te, preds[key], pnw, "a04", n_boot=n_boot, seed=seed,
                                 out_dir=out / f"boot_h{key}")
        s["delta_a04"] = float(b["observed"]["delta"])
        s["rel_reduction"] = float(-b["observed"]["delta"] / b["observed"]["mae_nw"])
        s["ci95_lo"], s["ci95_hi"] = float(b["ci95"][0]), float(b["ci95"][1])
        s["p_one_sided"] = float(b["p_one_sided"])
        rows.append(s)
        boots[key] = b
    s = metrics_row("NW", NW_H, te, pnw)
    s["seed"] = seed
    rows.append(s)

    # ---- full frozen decision at the primary bandwidth --------------------------
    pll = preds[H_PRIMARY]
    dll = diags[H_PRIMARY]
    te_out = te[["date", "store_id", "sku_id", "slot_id", "discount_rate", "action_valid", LABEL]].copy()
    te_out.insert(0, "seed", seed)
    te_out["pred_nw"] = pnw
    for key in H_GRID:
        te_out[f"pred_ll_h{key}"] = preds[key]
    te_out["pred_ll_havg"] = preds["havg"]
    te_out["ess_nw"] = dnw["ess"]
    te_out["ess_ll"] = dll["ess"]
    te_out["fallback_nw"] = dnw["fallback"]
    te_out["fallback_ll"] = dll["fallback"]
    te_out.to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")

    res = pd.DataFrame([metrics_row("NW", NW_H, te, pnw), metrics_row("LL", H_PRIMARY, te, pll)])
    res["fallback"] = [int(dnw["fallback"].sum()), int(dll["fallback"].sum())]
    res["ess_median"] = [float(np.median(dnw["ess"])), float(np.median(dll["ess"]))]
    res["wmax_max"] = [float(np.max(dnw["wmax"])), float(np.max(dll["wmax"]))]
    res.to_csv(out / "main_results.csv", index=False, encoding="utf-8-sig")

    bootstrap_pooled_day(te, pll, pnw, "a04", n_boot=n_boot, seed=seed, out_dir=out)
    bb = bootstrap_pooled_day(te, pll, pnw, "boundary", n_boot=n_boot, seed=seed, out_dir=out)

    hrows = []
    for mult in (0.8, 1.2):
        m = LocalLinear(H_PRIMARY * mult, cols).fit(Xtr, tr[LABEL].values, tr)
        p, dg = m.predict(Xte, te)
        r = metrics_row(f"LL_h{mult}", H_PRIMARY * mult, te, p)
        r["fallback"] = int(dg["fallback"].sum())
        r["ess_median"] = float(np.median(dg["ess"]))
        r["wmax_max"] = float(np.max(dg["wmax"]))
        hrows.append(r)
    pd.DataFrame(hrows).to_csv(out / "stability_h.csv", index=False, encoding="utf-8-sig")

    sku_leave_one_out(te, pll, pnw).to_csv(out / "sku_loo.csv", index=False, encoding="utf-8-sig")

    if do_perm:
        rng = np.random.default_rng(seed)
        keys = _block_key(tr)
        ytr = tr[LABEL].values
        # D12: permute discount_rate by feature name (cols[1] is inventory_start)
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
            p1 = KernelNW(NW_H, cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
            p2 = LocalLinear(H_PRIMARY, cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
            reps.append(float(np.abs(p1 - yte)[a04].mean() - np.abs(p2 - yte)[a04].mean()))
        reps = np.array(reps)
        (out / "permutation_discount.json").write_text(json.dumps(
            {"observed_gain": obs_gain,
             "p_one_sided": float((1 + np.sum(reps >= obs_gain)) / (1 + len(reps))),
             "n_rep": int(len(reps)), "null_mean": float(reps.mean()),
             "null_q95": float(np.quantile(reps, 0.95)),
             "permuted_column": {"name": "discount_rate", "index": int(col)}},
            ensure_ascii=False, indent=2), encoding="utf-8")

    cfg = {
        "data": {"path": str(csv.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(csv)},
        "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "features": {"n_features": int(Xtr.shape[1]), "kernel_cols": list(cols)},
        "nw": {"h": NW_H},
        "ll": {"h": H_PRIMARY, "lambda_rel": frozen["ll"]["lambda_rel"],
               "ridge_on_slopes_only": frozen["ll"]["ridge_on_slopes_only"]},
        "thresholds": frozen["thresholds"],
        "seed": seed,
        "code_files_sha256": code_hash(),
        "selection_rule": "none; bandwidth fixed at 1.2 (the value B's validation set selected)",
    }
    (out / "frozen_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    dec = make_decision(cfg, out, do_perm)

    rec = {"seed": seed, "is_B": seed == B_SEED, "h": H_PRIMARY,
           "n_a04": int(res.set_index("model").loc["NW"].n_a04),
           "n_days_a04": int(boots[H_PRIMARY]["observed"]["n_days"]),
           "nw_a04_MAE": float(res.set_index("model").loc["NW"].a04_MAE),
           "ll_a04_MAE": float(res.set_index("model").loc["LL"].a04_MAE),
           "delta_a04": float(boots[H_PRIMARY]["observed"]["delta"]),
           "rel_reduction": float(-boots[H_PRIMARY]["observed"]["delta"]
                                  / boots[H_PRIMARY]["observed"]["mae_nw"]),
           "ci95_lo": float(boots[H_PRIMARY]["ci95"][0]),
           "ci95_hi": float(boots[H_PRIMARY]["ci95"][1]),
           "boundary_delta": float(bb["observed"]["delta"]),
           "a56_increase": dec["checks"]["five_six_mae_increase"]["value"],
           "interior_increase": dec["checks"]["interior_mae_increase"]["value"],
           "overall_increase": dec["checks"]["overall_mae_increase"]["value"],
           "h_perturb": dec["checks"]["h_perturb"]["value"],
           "sku_direction": dec["checks"]["sku_direction"]["value"],
           "perm_p": dec["checks"].get("permutation_p", {}).get("value", float("nan")),
           "verdict": dec["verdict"], "primary_pass": dec["primary_pass"],
           "noninferiority_pass": dec["noninferiority_pass"],
           "stability_pass": dec["stability_pass"],
           "seconds": round(time.time() - t0, 1)}
    print(f"[seed {seed}] h=1.2 fixed  n_a04={rec['n_a04']} delta={rec['delta_a04']:+.4f} "
          f"rel={rec['rel_reduction']*100:+.2f}% CI=[{rec['ci95_lo']:+.3f},{rec['ci95_hi']:+.3f}] "
          f"verdict={rec['verdict']} ({rec['seconds']}s)", flush=True)
    return rows, rec


def pooled_by_h(seed_dirs: list[Path], n_boot: int) -> pd.DataFrame:
    out_rows = []
    frames = []
    for sd in seed_dirs:
        t = pd.read_csv(sd / "test_predictions.csv", encoding="utf-8-sig")
        # `bootstrap_pooled_day` clusters on the `date` column, so the seed must be
        # folded INTO the date. (An earlier version wrote a separate `cluster`
        # column, which the bootstrap ignored: the 10 seeds collapsed onto 30
        # calendar dates instead of ~183 seed-days, understating the number of
        # clusters. Those outputs are kept in `_superseded_date_cluster_20261215/`.)
        t["date"] = t["seed"].astype(str) + "_" + t["date"].astype(str)
        frames.append(t)
    df = pd.concat(frames, ignore_index=True)
    for key in [f"h{h}" for h in H_GRID] + ["havg"]:
        col = "pred_ll_" + key
        b = bootstrap_pooled_day(df, df[col].values, df["pred_nw"].values, "a04",
                                 n_boot=n_boot, seed=B_SEED, out_dir=FH / f"pooled_{key}")
        o = b["observed"]
        out_rows.append({"h": key, "n_a04": o["n_rows"], "n_clusters": o["n_days"],
                         "mae_nw": o["mae_nw"], "mae_ll": o["mae_ll"], "delta": o["delta"],
                         "rel_reduction": -o["delta"] / o["mae_nw"],
                         "ci95_lo": b["ci95"][0], "ci95_hi": b["ci95"][1],
                         "p_one_sided": b["p_one_sided"]})
    res = pd.DataFrame(out_rows)
    res.to_csv(FH / "pooled_by_h.csv", index=False, encoding="utf-8-sig")
    (FH / "pooled_by_h.json").write_text(json.dumps(out_rows, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(B_SEED, B_SEED + 10)))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-permutation", action="store_true")
    ap.add_argument("--pool-only", action="store_true",
                    help="skip the per-seed fits and re-pool from saved test_predictions.csv")
    a = ap.parse_args()

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    FH.mkdir(parents=True, exist_ok=True)

    if a.pool_only:
        summ = pd.read_csv(FH / "summary_fixed_h.csv", encoding="utf-8-sig")
        summ = summ[summ.seed.isin(seeds)].reset_index(drop=True)
    else:
        all_rows, recs = [], []
        for s in seeds:
            rows, rec = run_seed(s, frozen, a.n_boot, not a.skip_permutation)
            all_rows.extend(rows)
            recs.append(rec)

        by_h = pd.DataFrame(all_rows)
        by_h.to_csv(FH / "summary_by_h.csv", encoding="utf-8-sig", index=False)
        summ = pd.DataFrame(recs)
        summ.to_csv(FH / "summary_fixed_h.csv", encoding="utf-8-sig", index=False)

    dirs = [FH / f"seed{s}" for s in seeds]
    pooled = pooled_by_h(dirs, a.n_boot)

    rate = {"seeds": seeds, "h_primary": H_PRIMARY,
            "verdict_counts": {k: int(v) for k, v in summ.verdict.value_counts().items()},
            "primary_pass_count": int(summ.primary_pass.sum()),
            "noninferiority_pass_count": int(summ.noninferiority_pass.sum()),
            "stability_pass_count": int(summ.stability_pass.sum()),
            "ll_better_count": int((summ.rel_reduction > 0).sum()),
            "mean_rel_reduction": float(summ.rel_reduction.mean()),
            "pooled_by_h": pooled.to_dict(orient="records")}
    (FH / "pass_rate_fixed_h.json").write_text(
        json.dumps(rate, ensure_ascii=False, indent=2, default=bool), encoding="utf-8")

    print("\n== per-seed, h fixed at 1.2 ==")
    print(summ[["seed", "n_a04", "delta_a04", "rel_reduction", "ci95_lo", "ci95_hi",
                "overall_increase", "h_perturb", "verdict"]].round(4).to_string(index=False))
    print("\n== pooled across seeds, by h ==")
    print(pooled.round(4).to_string(index=False))
    print("\nverdict counts:", rate["verdict_counts"], "| LL better in",
          rate["ll_better_count"], "of", len(seeds), "seeds")


if __name__ == "__main__":
    main()
