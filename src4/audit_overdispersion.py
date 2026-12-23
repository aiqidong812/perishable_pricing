"""B1: overdispersion diagnostics and quasi-Poisson / NB-GLM sensitivity.

Reads the frozen Assignment 4 data and result files.  Writes only to
``experiments4/results/audit``; never overwrites frozen results.

The Poisson GAM point estimates are kept as-is.  Quasi-Poisson correction is
applied to the already-fitted pointwise bands on the link scale.  The NB GLM
is a *sensitivity* with the same spline/categorical design, not a replacement
for the pyGAM model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix
import statsmodels.api as sm
from scipy.linalg import qr

from src4.data import DATA_A, design, make_codes, prepare
from src4.models import GAMModel, metric_row

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments4" / "results"
OUT = RES / "audit"
OUT.mkdir(parents=True, exist_ok=True)

K_DISP = 12.0
ALPHA_GEN = 1.0 / K_DISP


def _deviance(y: np.ndarray, mu: np.ndarray) -> float:
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    term = np.zeros_like(y)
    pos = y > 0
    term[pos] = y[pos] * np.log(y[pos] / mu[pos])
    return float(2.0 * np.sum(term - (y - mu)))


def _diag_row(scope: str, y: np.ndarray, mu: np.ndarray, note: str = "") -> dict:
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    n = len(y)
    phi = float(np.sum((y - mu) ** 2 / mu) / (n - 1))
    dev = _deviance(y, mu)
    return {
        "scope": scope,
        "n": n,
        "mean": float(y.mean()),
        "var": float(y.var(ddof=1)),
        "var_mean": float(y.var(ddof=1) / y.mean()),
        "pearson_phi": phi,
        "deviance": dev,
        "deviance_df": float(dev / (n - 1)),
        "expected_nb12_phi": float(1.0 + mu.mean() / K_DISP),
        "note": note,
    }


def overdispersion() -> tuple[pd.DataFrame, dict]:
    allrows, valid, tr, va, te = prepare()
    q = valid[valid["demand_mean_latent"] > 0].copy()
    rows = [_diag_row("all_valid", q["demand_realized"], q["demand_mean_latent"])]
    qt = q[q["split"] == "test"]
    rows.append(_diag_row("test_valid", qt["demand_realized"], qt["demand_mean_latent"]))
    for a in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        z = q[np.isclose(q["discount_rate"], a)]
        if len(z) > 1:
            rows.append(_diag_row(f"discount_{a:.1f}", z["demand_realized"], z["demand_mean_latent"]))
    df = pd.DataFrame(rows)

    summary = {
        "K_DISP": K_DISP,
        "alpha_generator": ALPHA_GEN,
        "all_valid": rows[0],
        "test_valid": rows[1],
        "by_discount": {r["scope"]: r for r in rows[2:]},
    }
    gs = json.loads((RES / "gam_summary.json").read_text(encoding="utf-8"))
    summary["gam_training"] = {
        "deviance": gs["deviance"],
        "edf_total": gs["edf_total"],
        "deviance_df": float(gs["deviance"] / (11061 - gs["edf_total"])),
        "aic_reported_but_not_used_for_cross_family": gs["aic"],
    }
    # Fitted-model Pearson phi on the test rows (descriptive; not model selection).
    tp = pd.read_csv(RES / "test_predictions.csv", encoding="utf-8-sig")
    fitted = {}
    for m in ("GAM", "LightGBM"):
        p = np.clip(tp[f"pred_{m}"].to_numpy(float), 1e-9, None)
        y = tp["demand_realized"].to_numpy(float)
        fitted[m] = float(np.sum((y - p) ** 2 / p) / (len(y) - 1))
    summary["fitted_test_phi"] = fitted
    return df, summary


def quasi_effects(summary: dict) -> pd.DataFrame:
    pe = pd.read_csv(RES / "partial_effects.csv", encoding="utf-8-sig")
    phi_all = float(summary["all_valid"]["pearson_phi"])
    phi_disc = {k.replace("discount_", ""): float(v["pearson_phi"])
                for k, v in summary["by_discount"].items()}
    out = pe.copy()
    used = []
    lo_q, hi_q, ratio, sefac = [], [], [], []
    for _, r in pe.iterrows():
        phi = phi_disc.get(f"{float(r['value']):.1f}", phi_all) if r["variable"] == "discount_rate" else phi_all
        # The saved band is exp(link +/- 1.96*se) relative to a fixed baseline.
        # Recover the link-scale se from the reported multiplicative band.
        se = math.log(float(r["hi"]) / float(r["lo"])) / (2.0 * 1.96)
        fac = math.exp(1.96 * se * math.sqrt(phi))
        lo_q.append(float(r["effect"]) / fac)
        hi_q.append(float(r["effect"]) * fac)
        ratio.append(fac)
        sefac.append(math.sqrt(phi))
        used.append(phi)
    out["phi_used"] = used
    out["lo_quasi"] = lo_q
    out["hi_quasi"] = hi_q
    out["bound_factor"] = ratio
    out["se_factor"] = sefac
    out["width_ratio"] = (out["hi_quasi"] - out["lo_quasi"]) / (out["hi"] - out["lo"])
    out["method"] = "link-scale se recovered from existing 95% band, multiplied by sqrt(phi); approximation"
    return out


def nb_glm() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    _, _, tr, va, te = prepare()
    formula = (
        "bs(discount_rate, df=8, degree=3) + "
        "bs(inventory_start, df=10, degree=3) + "
        "bs(shelf_life_remaining_h, df=8, degree=3) + "
        "bs(demand_forecast, df=10, degree=3) + "
        "C(sku_id) + C(store_id) + C(slot_id) + C(is_weekend) + C(weather)"
    )
    Xtr_df = dmatrix(formula, tr, return_type="dataframe")
    # B-spline blocks contain implicit constants, so the raw design is
    # rank-deficient.  Keep a maximal independent column set via pivoted QR;
    # this is a sensitivity specification, not a claim that the basis is
    # identical to pyGAM's penalized basis.
    raw = np.asarray(Xtr_df, float)
    rank = int(np.linalg.matrix_rank(raw))
    _, _, piv = qr(raw, pivoting=True, mode="economic")
    keep = sorted(int(i) for i in piv[:rank])
    drop = [i for i in range(raw.shape[1]) if i not in set(keep)]
    Xtr = np.asarray(Xtr_df, float)[:, keep]
    Xva = np.asarray(build_design_matrices([Xtr_df.design_info], va)[0], float)[:, keep]
    Xte = np.asarray(build_design_matrices([Xtr_df.design_info], te)[0], float)[:, keep]
    ytr = tr["demand_realized"].to_numpy(float)
    # Generator-consistent alpha = 1/12; this is an environment-truth
    # sensitivity, not a deployable model-selection result.
    fam = sm.families.NegativeBinomial(alpha=ALPHA_GEN)
    res = sm.GLM(ytr, Xtr, family=fam).fit(maxiter=200, disp=0)
    pred_va = np.clip(np.asarray(res.predict(Xva), float), 0, None)
    pred_te = np.clip(np.asarray(res.predict(Xte), float), 0, None)
    metrics = pd.DataFrame([
        metric_row(va, pred_va, model="NB-GLM-alpha1/12", label="demand_realized"),
        metric_row(te, pred_te, model="NB-GLM-alpha1/12", label="demand_realized"),
    ])

    # Partial-effect style predictions at a reference frame; normalize to the
    # discount=1 baseline.  This is a sensitivity, not a pyGAM partial effect.
    ref = pd.DataFrame([{
        "discount_rate": 1.0,
        "inventory_start": float(tr["inventory_start"].median()),
        "shelf_life_remaining_h": float(tr["shelf_life_remaining_h"].median()),
        "demand_forecast": float(tr["demand_forecast"].median()),
        "sku_id": sorted(tr["sku_id"].astype(str).unique())[0],
        "store_id": sorted(tr["store_id"].astype(str).unique())[0],
        "slot_id": sorted(tr["slot_id"].astype(str).unique())[0],
        "is_weekend": sorted(tr["is_weekend"].astype(str).unique())[0],
        "weather": sorted(tr["weather"].astype(str).unique())[0],
    }])
    grids = {
        "discount_rate": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "inventory_start": np.linspace(float(tr["inventory_start"].quantile(.05)),
                                        float(tr["inventory_start"].quantile(.95)), 9).tolist(),
        "shelf_life_remaining_h": np.linspace(float(tr["shelf_life_remaining_h"].quantile(.05)),
                                               float(tr["shelf_life_remaining_h"].quantile(.95)), 9).tolist(),
        "demand_forecast": np.linspace(float(tr["demand_forecast"].quantile(.05)),
                                        float(tr["demand_forecast"].quantile(.95)), 9).tolist(),
    }
    rows = []
    for var, vals in grids.items():
        for v in vals:
            z = ref.copy()
            z[var] = v
            X = np.asarray(build_design_matrices([Xtr_df.design_info], z)[0], float)[:, keep]
            Xa = X
            eta = np.asarray(Xa @ np.asarray(res.params, float), float)
            cov = np.asarray(res.cov_params(), float)
            se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Xa, cov, Xa), 0))
            rows.append({
                "variable": var, "value": float(v),
                "pred": float(np.clip(np.exp(np.clip(eta, -20, 20))[0], 0, None)),
                "lo": float(np.clip(np.exp(np.clip(eta - 1.96 * se, -20, 20))[0], 0, None)),
                "hi": float(np.clip(np.exp(np.clip(eta + 1.96 * se, -20, 20))[0], 0, None)),
                "alpha": ALPHA_GEN,
            })
    pe = pd.DataFrame(rows)
    # normalize each variable by its discount=1 / reference baseline
    for var in grids:
        base = pe[(pe.variable == var) & (pe.value == (1.0 if var == "discount_rate" else
                  float(ref[var].iloc[0])))]["pred"]
        if len(base) == 0:
            base = pe[(pe.variable == var) & (pe.value == pe[pe.variable == var].value.iloc[0])]["pred"]
        b = float(base.iloc[0])
        m = pe.variable == var
        for c in ("pred", "lo", "hi"):
            pe.loc[m, c + "_rel"] = pe.loc[m, c] / max(b, 1e-9)
    info = {
        "formula": formula,
        "alpha": ALPHA_GEN,
        "alpha_note": "generator-consistent alpha=1/12; environment-truth sensitivity, not model selection",
        "converged": bool(res.converged),
        "rank_before": int(np.linalg.matrix_rank(np.asarray(Xtr_df, float))),
        "rank_after": int(np.linalg.matrix_rank(Xtr)),
        "dropped_columns": [str(Xtr_df.columns[i]) for i in drop],
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "params": int(len(res.params)),
    }
    return metrics, pe, info


def nb_glm_linear() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stable NB GLM with the same raw feature set as OLS (no spline basis)."""
    _, _, tr, va, te = prepare()
    codes = make_codes(tr)
    Xtr0, names = design(tr, codes)
    Xva0, _ = design(va, codes)
    Xte0, _ = design(te, codes)
    Xtr = sm.add_constant(Xtr0, has_constant="add")
    Xva = sm.add_constant(Xva0, has_constant="add")
    Xte = sm.add_constant(Xte0, has_constant="add")
    ytr = tr["demand_realized"].to_numpy(float)
    res = sm.GLM(ytr, Xtr, family=sm.families.NegativeBinomial(alpha=ALPHA_GEN)).fit(maxiter=200, disp=0)
    pred_va = np.clip(np.asarray(res.predict(Xva), float), 0, None)
    pred_te = np.clip(np.asarray(res.predict(Xte), float), 0, None)
    metrics = pd.DataFrame([
        metric_row(va, pred_va, model="NB-GLM-linear-alpha1/12", label="demand_realized"),
        metric_row(te, pred_te, model="NB-GLM-linear-alpha1/12", label="demand_realized"),
    ])
    ref = pd.DataFrame([{
        "discount_rate": 1.0,
        "inventory_start": float(tr["inventory_start"].median()),
        "shelf_life_remaining_h": float(tr["shelf_life_remaining_h"].median()),
        "demand_forecast": float(tr["demand_forecast"].median()),
        "sku_id": sorted(tr["sku_id"].astype(str).unique())[0],
        "store_id": sorted(tr["store_id"].astype(str).unique())[0],
        "slot_id": sorted(tr["slot_id"].astype(str).unique())[0],
        "is_weekend": sorted(tr["is_weekend"].astype(str).unique())[0],
        "weather": sorted(tr["weather"].astype(str).unique())[0],
    }])
    grids = {
        "discount_rate": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "inventory_start": sorted(set(np.linspace(float(tr["inventory_start"].quantile(.05)),
                                                    float(tr["inventory_start"].quantile(.95)), 9).round(6).tolist()
                                      + [float(ref["inventory_start"].iloc[0])])),
        "shelf_life_remaining_h": sorted(set(np.linspace(float(tr["shelf_life_remaining_h"].quantile(.05)),
                                                           float(tr["shelf_life_remaining_h"].quantile(.95)), 9).round(6).tolist()
                                             + [float(ref["shelf_life_remaining_h"].iloc[0])])),
        "demand_forecast": sorted(set(np.linspace(float(tr["demand_forecast"].quantile(.05)),
                                                    float(tr["demand_forecast"].quantile(.95)), 9).round(6).tolist()
                                      + [float(ref["demand_forecast"].iloc[0])])),
    }
    rows = []
    for var, vals in grids.items():
        for v in vals:
            z = ref.copy()
            z[var] = v
            X0, _ = design(z, codes)
            X = sm.add_constant(X0, has_constant="add")
            eta = np.asarray(X @ np.asarray(res.params, float), float)
            cov = np.asarray(res.cov_params(), float)
            se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, cov, X), 0))
            rows.append({
                "variable": var, "value": float(v),
                "pred": float(np.clip(np.exp(np.clip(eta, -20, 20))[0], 0, None)),
                "lo": float(np.clip(np.exp(np.clip(eta - 1.96 * se, -20, 20))[0], 0, None)),
                "hi": float(np.clip(np.exp(np.clip(eta + 1.96 * se, -20, 20))[0], 0, None)),
                "alpha": ALPHA_GEN,
            })
    pe = pd.DataFrame(rows)
    for var in grids:
        z = ref.copy()
        if var == "discount_rate":
            z[var] = 1.0
        X0, _ = design(z, codes)
        X = sm.add_constant(X0, has_constant="add")
        b = float(np.clip(np.exp(np.clip(float((X @ res.params)[0]), -20, 20)), 0, None))
        m = pe.variable == var
        for c in ("pred", "lo", "hi"):
            pe.loc[m, c + "_rel"] = pe.loc[m, c] / max(b, 1e-9)
    info = {"family": "NegativeBinomial(alpha=1/12)", "features": names,
            "converged": bool(res.converged), "n_params": int(len(res.params)),
            "note": "linear NB GLM; stable distributional sensitivity, not a GAM"}
    return metrics, pe, info


def main():
    diag, summary = overdispersion()
    diag.to_csv(OUT / "overdispersion_diagnostics.csv", index=False, encoding="utf-8-sig")
    qe = quasi_effects(summary)
    qe.to_csv(OUT / "partial_effects_quasi.csv", index=False, encoding="utf-8-sig")
    metrics, nbe, info = nb_glm()
    metrics.to_csv(OUT / "nb_glm_metrics.csv", index=False, encoding="utf-8-sig")
    nbe.to_csv(OUT / "nb_glm_partial_effects.csv", index=False, encoding="utf-8-sig")
    lmetrics, lpe, linfo = nb_glm_linear()
    lmetrics.to_csv(OUT / "nb_glm_linear_metrics.csv", index=False, encoding="utf-8-sig")
    lpe.to_csv(OUT / "nb_glm_linear_partial_effects.csv", index=False, encoding="utf-8-sig")
    summary["nb_glm"] = info
    summary["nb_glm_linear"] = linfo
    (OUT / "overdispersion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(diag.to_string(index=False))
    print("\nNB GLM metrics\n", metrics[["model", "label", "n", "MAE", "RMSE", "Bias", "R2"]].round(4).to_string(index=False))
    print("\nNB GLM linear metrics\n", lmetrics[["model", "label", "n", "MAE", "RMSE", "Bias", "R2"]].round(4).to_string(index=False))
    print("\nquasi correction (first rows)\n", qe[["variable", "value", "effect", "lo", "hi", "lo_quasi", "hi_quasi", "se_factor", "width_ratio"]].head(10).round(4).to_string(index=False))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
