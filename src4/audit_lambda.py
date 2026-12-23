"""B2: extended smoothing-parameter grid, validation-only.

Fits Poisson GAMs on the training split and evaluates on the validation split.
The frozen test split is never read here.  Existing lambda=100 result is kept
as a reference; larger values are a sensitivity/specification check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src4.data import design, make_codes, prepare
from src4.evaluation import partial_effects
from src4.models import GAMModel, metric_row

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments4" / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

LAMS = [0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]


def main():
    _, _, tr, va, te = prepare()
    codes = make_codes(tr)
    Xtr, _ = design(tr, codes)
    Xva, _ = design(va, codes)
    ytr = tr["demand_realized"].to_numpy(float)
    yva = va["demand_realized"].to_numpy(float)

    rows, pes = [], []
    for lam in LAMS:
        m = GAMModel(family="poisson", lam=float(lam), interaction=False,
                     n_splines=(8, 10, 8, 10)).fit(Xtr, ytr)
        p = m.predict(Xva)
        met = metric_row(va, p, model=f"GAM-poisson-lam{lam:g}")
        s = m.summary()
        met.update({
            "lam": float(lam),
            "edf_total": float(s["edf_total"]),
            "fit_seconds": float(s["fit_seconds"]),
            "n_terms": int(len(s["terms"])),
        })
        for i, t in enumerate(s["terms"]):
            met[f"term_{i}_edof"] = float(t["edof"])
        rows.append(met)
        pe = partial_effects(m, Xtr, codes, "poisson")
        pe["lam"] = float(lam)
        pes.append(pe)
        print(f"lam={lam:<8g} val_MAE={met['MAE']:.6f} val_RMSE={met['RMSE']:.6f} EDF={met['edf_total']:.3f}")
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "lambda_grid.csv", index=False, encoding="utf-8-sig")
    pd.concat(pes, ignore_index=True).to_csv(
        OUT / "lambda_partial_effects.csv", index=False, encoding="utf-8-sig")
    summary = {
        "grid": LAMS,
        "selection": "validation overall MAE only; frozen test not read",
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test_not_read": int(len(te)),
        "rows": grid[["lam", "MAE", "RMSE", "Bias", "R2", "MAE_a04",
                      "MAE_boundary", "MAE_interior", "edf_total"]].to_dict(orient="records"),
    }
    (OUT / "lambda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n", grid[["lam", "MAE", "RMSE", "Bias", "R2", "MAE_a04",
                      "MAE_boundary", "MAE_interior", "edf_total"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
