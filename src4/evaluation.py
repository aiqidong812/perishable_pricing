"""Stage 2: one-shot test evaluation of the frozen A4 configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (CAT, DATA_A, DATA_B, LABEL, NUM, SECONDARY, design,
                   design_ohe, level_lookup, make_codes, prepare, sha256)
from .models import (GAMModel, KernelModel, LGBMModel, LinearModel, by_discount,
                     metric_row)
from .protocol import CONFIG, OUT, code_sha256, save_json

KEY = ["date", "store_id", "sku_id", "slot_id"]


def key_frame(d):
    x = d[KEY].copy()
    for c in KEY:
        x[c] = x[c].astype(str)
    return x.reset_index(drop=True)


def kernel_design():
    from src3.data import A_CSV, build_matrices, load as kload, splits as ksplit, valid_only
    kd = valid_only(kload(A_CSV))
    ktr, kva, kte = ksplit(kd)
    Xtr, Xva, Xte, names = build_matrices(ktr, kva, kte)
    return ktr, kva, kte, Xtr, Xva, Xte, names


def bootstrap_delta(df, pred_a, pred_b, mask, n_boot, seed):
    a = np.asarray(pred_a, float)
    b = np.asarray(pred_b, float)
    y = df[LABEL].to_numpy(float)
    mask = np.asarray(mask, bool)
    ea = np.abs(a[mask] - y[mask])
    eb = np.abs(b[mask] - y[mask])
    dates = df.loc[mask, "date"].astype(str).to_numpy()
    days = np.unique(dates)
    idx = {d: np.where(dates == d)[0] for d in days}
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for k in range(n_boot):
        draw = rng.choice(days, len(days), replace=True)
        take = np.concatenate([idx[d] for d in draw])
        reps[k] = float(ea[take].mean() - eb[take].mean())
    obs = float(ea.mean() - eb.mean())
    return {
        "delta": obs,
        "ci_low": float(np.quantile(reps, 0.025)),
        "ci_high": float(np.quantile(reps, 0.975)),
        "frac_delta_ge0": float((reps >= 0).mean()),
        "n_boot": int(n_boot),
        "n_rows": int(mask.sum()),
        "n_days": int(len(days)),
        "note": "delta = MAE_GAM - MAE_baseline; negative means GAM lower error",
    }


def partial_effects(gam, Xtr, codes, family, n_grid=40, n_ref=1500):
    rng = np.random.default_rng(20261218)
    n = min(n_ref, len(Xtr))
    take = np.sort(rng.choice(len(Xtr), n, replace=False))
    Xref = Xtr[take].copy()
    rows = []
    levels = level_lookup(codes)
    for j, var in enumerate(NUM):
        if var == "discount_rate":
            grid = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        else:
            grid = np.quantile(Xtr[:, j], np.linspace(0.01, 0.99, n_grid))
        base = None
        for v in np.unique(np.round(grid, 6)):
            Xg = Xref.copy()
            Xg[:, j] = v
            pdv, band = gam.model.partial_dependence(term=j, X=Xg, width=0.95)
            pdv, band = np.asarray(pdv), np.asarray(band)
            lo, hi = band[:, 0], band[:, 1]
            if base is None:
                base = float(np.mean(pdv))
            if family == "poisson":
                eff, elo, ehi = np.exp(pdv - base), np.exp(lo - base), np.exp(hi - base)
            else:
                eff, elo, ehi = pdv - base, lo - base, hi - base
            rows.append({
                "variable": var, "level": "", "value": float(v),
                "effect": float(np.mean(eff)), "lo": float(np.mean(elo)),
                "hi": float(np.mean(ehi)), "n_support": int(np.sum(np.isclose(Xtr[:, j], v))),
            })
    # factor terms: 4..8
    for t, var in enumerate(CAT, start=len(NUM)):
        pdv, band = gam.model.partial_dependence(term=t, X=Xref, width=0.95)
        pdv, band = np.asarray(pdv), np.asarray(band)
        lo, hi = band[:, 0], band[:, 1]
        base = float(np.mean(pdv))
        if family == "poisson":
            eff, elo, ehi = np.exp(pdv - base), np.exp(lo - base), np.exp(hi - base)
        else:
            eff, elo, ehi = pdv - base, lo - base, hi - base
        codes_col = Xref[:, t].astype(int)
        for code in sorted(np.unique(codes_col)):
            m = codes_col == code
            rows.append({
                "variable": var, "level": levels[var].get(int(code), str(code)),
                "value": np.nan, "effect": float(eff[m].mean()),
                "lo": float(elo[m].mean()), "hi": float(ehi[m].mean()),
                "n_support": int(np.sum(Xtr[:, t].astype(int) == code)),
            })
    return pd.DataFrame(rows)


def main(force=False):
    if not CONFIG.exists():
        raise SystemExit("run python -m src4.selection first")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg.get("test_evaluated") and not force:
        raise SystemExit("test already evaluated; refusing a second read (use --force only for a mechanical rerun)")
    if sha256(DATA_A) != cfg["data"]["A_sha256"]:
        raise SystemExit("A data hash mismatch")
    if sha256(DATA_B) != cfg["data"]["B_sha256"]:
        raise SystemExit("B data hash mismatch")
    if code_sha256() != cfg["code_sha256"]:
        raise SystemExit("src4 model/data code changed after selection; rerun selection")
    OUT.mkdir(parents=True, exist_ok=True)
    _, v, tr, va, te = prepare(DATA_A)
    codes = make_codes(tr)
    Xtr, _ = design(tr, codes)
    Xte, _ = design(te, codes)
    Xtr_ohe, _, Xte_ohe, _, _ = design_ohe(tr, va, te)
    ytr = tr[LABEL].to_numpy(float)
    yte = te[LABEL].to_numpy(float)
    sel = cfg["selected"]

    models = {}
    preds = {}
    ols = LinearModel().fit(Xtr_ohe, ytr)
    models["OLS"] = ols
    preds["OLS"] = ols.predict(Xte_ohe)

    for name in ("NW", "LL"):
        s = sel[name.lower()]
        ktr, kva, kte, Ktr, Kva, Kte, knames = kernel_design()
        assert key_frame(te).equals(key_frame(kte))
        m = KernelModel(s["kind"], float(s["h"]), tuple(s["kernel_cols"])).fit(Ktr, ytr, ktr)
        p, diag = m.predict(Kte, kte)
        models[name] = m
        preds[name] = p
        pd.DataFrame({"date": te["date"].values, "store_id": te["store_id"].values,
                      "sku_id": te["sku_id"].values, "slot_id": te["slot_id"].values,
                      "ess": diag["ess"], "wmax": diag["wmax"]}).to_csv(
            OUT / f"kernel_diag_{name.lower()}.csv", index=False, encoding="utf-8-sig")

    gs = sel["gam"]
    gam = GAMModel(family=gs["family"], lam=float(gs["lam"]),
                   interaction=bool(gs["interaction"]),
                   n_splines=tuple(gs["n_splines"])).fit(Xtr, ytr)
    models["GAM"] = gam
    preds["GAM"] = gam.predict(Xte)

    ls = sel["lgbm"]
    params = dict(ls["params"])
    params["n_estimators"] = int(ls["n_estimators"])
    lgbm = LGBMModel(**params).fit(Xtr_ohe, ytr)
    models["LightGBM"] = lgbm
    preds["LightGBM"] = lgbm.predict(Xte_ohe)

    metrics = []
    bys = []
    for name, p in preds.items():
        metrics.append(metric_row(te, p, LABEL, name))
        b = by_discount(te, p, LABEL, name)
        bys.append(b)
    mdf = pd.DataFrame(metrics).sort_values("MAE")
    mdf.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(bys, ignore_index=True).to_csv(OUT / "test_by_discount.csv", index=False, encoding="utf-8-sig")

    pout = te[KEY + ["discount_rate", "censored_flag", LABEL]].copy()
    for name, p in preds.items():
        pout[f"pred_{name}"] = p
    pout.to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")

    masks = {
        "all": np.ones(len(te), bool),
        "a04": (te["discount_rate"].to_numpy(float) == 0.4),
        "boundary": (te["discount_rate"].to_numpy(float) <= 0.5),
    }
    brows = []
    for base_name in ("OLS", "NW", "LL", "LightGBM"):
        for subset, mask in masks.items():
            b = bootstrap_delta(te, preds["GAM"], preds[base_name], mask,
                                 int(cfg["n_boot"]), int(cfg["seed"]))
            b.update({"comparison": f"GAM-{base_name}", "subset": subset})
            brows.append(b)
    bdf = pd.DataFrame(brows)
    bdf.to_csv(OUT / "bootstrap_deltas.csv", index=False, encoding="utf-8-sig")

    # B-seed external check: fit on A train, predict B test; no tuning.
    _, vb, trb, vab, teb = prepare(DATA_B)
    Xb, _ = design(teb, codes)
    _, _, Xb_ohe, _, _ = design_ohe(tr, va, teb)
    ext = []
    for name, model, X in (("GAM", gam, Xb), ("OLS", ols, Xb_ohe), ("LightGBM", lgbm, Xb_ohe)):
        ext.append(metric_row(teb, model.predict(X), LABEL, name))
    pd.DataFrame(ext).to_csv(OUT / "external_B_metrics.csv", index=False, encoding="utf-8-sig")

    # Secondary deployment proxy: observed sales are censored by stockouts.
    gam_sales = GAMModel(family="poisson", lam=float(gs["lam"]),
                         interaction=False, n_splines=tuple(gs["n_splines"])).fit(Xtr, tr[SECONDARY].to_numpy(float))
    ps = gam_sales.predict(Xte)
    sales_rows = [
        metric_row(te, ps, SECONDARY, "GAM-Poisson"),
        metric_row(te[te.censored_flag == 0], ps[te.censored_flag.to_numpy() == 0], SECONDARY, "GAM-Poisson-uncensored"),
    ]
    pd.DataFrame(sales_rows).to_csv(OUT / "units_sold_metrics.csv", index=False, encoding="utf-8-sig")

    pe = partial_effects(gam, Xtr, codes, gs["family"])
    pe.to_csv(OUT / "partial_effects.csv", index=False, encoding="utf-8-sig")

    summary = {
        "config": cfg,
        "gam_summary": gam.summary(),
        "test_metrics": mdf.to_dict(orient="records"),
        "B_metrics": ext,
        "units_sold_metrics": sales_rows,
        "bootstrap_note": "day-cluster pooled-row bootstrap; delta=MAE_GAM - MAE_baseline",
        "config_sha256_before": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "test_rows": int(len(te)),
        "test_a04_rows": int(masks["a04"].sum()),
        "test_boundary_rows": int(masks["boundary"].sum()),
        "test_dates": int(te["date"].nunique()),
        "selected": sel,
    }
    save_json(OUT / "evaluation_summary.json", summary)
    cfg["test_evaluated"] = True
    cfg["test_evaluated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    save_json(CONFIG, cfg)
    save_json(OUT / "test_manifest.json", {
        "evaluated_at": cfg["test_evaluated_at"],
        "test_rows": int(len(te)),
        "test_a04_rows": int(masks["a04"].sum()),
        "test_boundary_rows": int(masks["boundary"].sum()),
        "data_sha256": cfg["data"]["A_sha256"],
        "code_sha256": code_sha256(),
        "note": "single test evaluation after validation-only freeze",
    })
    print(mdf[["model", "MAE", "RMSE", "Bias", "MAE_a04", "Bias_a04", "MAE_boundary"]].round(4).to_string(index=False))
    print("bootstrap", bdf[["comparison", "subset", "delta", "ci_low", "ci_high"]].round(4).to_string(index=False))
    print("external B", pd.DataFrame(ext)[["model", "MAE", "Bias", "MAE_a04"]].round(4).to_string(index=False))
    print("units sold", pd.DataFrame(sales_rows)[["model", "MAE", "Bias", "n"]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    main(force=args.force)
