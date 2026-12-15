"""Post-hoc exploratory rerun of the discount permutation with the correct column.

D12 (reports3/deviations.md): the original permutation stage in
`src3/run_experiments.py`, `experiments3/scripts/20_multiseed.py` and
`experiments3/scripts/21_fixed_bandwidth.py` used `kernel_cols[1]`, which is
`inventory_start` (feature index 33), not `discount_rate` (feature index 32).
This script repeats the protocol exactly (same blocks, models, h from the
frozen config, 200 reps, same MC seed) but permutes `discount_rate` by feature
name. Outputs go to NEW files; frozen `permutation_discount.*` and
`decision.json` are not touched and remain the authoritative (pre-D12) records.

    python experiments3/scripts/23_permutation_discount_rate_fixed.py --version both
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src3.data import LABEL, build_matrices, config_for, csv_for, load, results_dir_for, splits  # noqa: E402
from src3.kernel import KernelNW, LocalLinear, _block_key  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(version: str, n_rep: int = 200) -> dict:
    cfg = json.loads(config_for(version).read_text(encoding="utf-8"))
    csv = csv_for(version)
    if sha(csv) != cfg["data"]["sha256"]:
        raise SystemExit(f"{version} data hash mismatch; refusing to run")
    out = results_dir_for(version)
    seed = int(cfg.get("decision_rules", {}).get("mc_seed", 20250601))

    d = load(csv)
    v = d[d.action_valid == 1].copy()
    tr, va, te = splits(v)
    Xtr, Xva, Xte, names = build_matrices(tr, va, te)
    cols = tuple(int(c) for c in cfg["features"]["kernel_cols"])
    col = names.index("discount_rate")
    if col != cols[0]:
        raise SystemExit(f"discount_rate column {col} != kernel_cols[0] {cols[0]}")
    h_ll = float(cfg["ll"]["h"])

    nw_h = float(cfg["nw"]["h"])
    pnw = KernelNW(nw_h, cols).fit(Xtr, tr[LABEL].values, tr).predict(Xte, te, return_diag=False)
    pll = LocalLinear(h_ll, cols).fit(Xtr, tr[LABEL].values, tr).predict(Xte, te, return_diag=False)
    a04 = te["discount_rate"].values == 0.4
    yte = te[LABEL].values
    obs_gain = float(np.abs(pnw - yte)[a04].mean() - np.abs(pll - yte)[a04].mean())

    rng = np.random.default_rng(seed)
    keys = _block_key(tr)
    ytr = tr[LABEL].values
    reps = []
    t0 = time.time()
    for b in range(n_rep):
        Xp = Xtr.copy()
        for blk in np.unique(keys):
            m = keys == blk
            Xp[m, col] = rng.permutation(Xp[m, col])
        p1 = KernelNW(nw_h, cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
        p2 = LocalLinear(h_ll, cols).fit(Xp, ytr, tr).predict(Xte, te, return_diag=False)
        reps.append(float(np.abs(p1 - yte)[a04].mean() - np.abs(p2 - yte)[a04].mean()))
        if (b + 1) % 50 == 0:
            print(f"  [{version}] {b + 1}/{n_rep} reps ({time.time() - t0:.0f}s)", flush=True)
    reps = np.array(reps)
    pval = float((1 + np.sum(reps >= obs_gain)) / (1 + len(reps)))
    res = {
        "version": version,
        "kind": "post-hoc exploratory rerun (D12 fix); not part of frozen decision",
        "permuted_column": {"name": "discount_rate", "index": int(col)},
        "n_rep": int(n_rep), "mc_seed": seed,
        "nw_h": nw_h, "ll_h": h_ll,
        "n_a04_test": int(a04.sum()),
        "observed_gain": obs_gain,
        "p_one_sided": pval,
        "null_mean": float(reps.mean()),
        "null_q95": float(np.quantile(reps, 0.95)),
        "null_sd": float(reps.std(ddof=1)),
    }
    pd.DataFrame({"rep": np.arange(1, len(reps) + 1), "gain": reps}).to_csv(
        out / "permutation_discount_rate_fixed.csv", index=False, encoding="utf-8-sig")
    (out / "permutation_discount_rate_fixed.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{version}] obs_gain={obs_gain:.4f} null_mean={res['null_mean']:.4f} "
          f"q95={res['null_q95']:.4f} p={pval:.4f} -> {out / 'permutation_discount_rate_fixed.json'}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["B", "C", "both"], default="both")
    ap.add_argument("--n-rep", type=int, default=200)
    a = ap.parse_args()
    vs = ["B", "C"] if a.version == "both" else [a.version]
    for ver in vs:
        run(ver, a.n_rep)
