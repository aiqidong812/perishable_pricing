"""Stage 1: validation-only model selection; the test split is never read here."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (CAT, DATA_A, DATA_B, LABEL, NUM, design, design_ohe,
                   make_codes, prepare, sha256)
from .models import GAMModel, KernelModel, LGBMModel, LinearModel, metric_row
from .protocol import CONFIG, OUT, code_sha256, save_json

SEED = 20261218
N_BOOT = 1000
GAM_LAMS = (0.1, 1.0, 10.0, 100.0)
NW_GRID = (0.4, 0.6, 0.8, 1.0, 1.2)
LL_GRID = (0.6, 0.8, 1.0, 1.2, 1.5)


def _val_row(model, spec, pred, va, secs):
    r = metric_row(va, pred, LABEL, model)
    r.update({"spec": json.dumps(spec, ensure_ascii=False), "seconds": round(float(secs), 3)})
    return r


def kernel_design():
    from src3.data import A_CSV, build_matrices, load as kload, splits as ksplit, valid_only
    kd = valid_only(kload(A_CSV))
    ktr, kva, kte = ksplit(kd)
    Xtr, Xva, Xte, names = build_matrices(ktr, kva, kte)
    return ktr, kva, kte, Xtr, Xva, Xte, names


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, v, tr, va, te = prepare(DATA_A)
    assert len(tr) == 11061 and len(va) == 2725 and len(te) == 2705
    codes = make_codes(tr)
    Xtr, Xva = design(tr, codes)[0], design(va, codes)[0]
    Xtr_ohe, Xva_ohe, _, _, _ = design_ohe(tr, va, te)
    ktr, kva, kte, Ktr, Kva, Kte, knames = kernel_design()
    key = ["date", "store_id", "sku_id", "slot_id"]
    def key_frame(d):
        x = d[key].copy()
        for c in key:
            x[c] = x[c].astype(str)
        return x.reset_index(drop=True)
    assert key_frame(tr).equals(key_frame(ktr))
    assert key_frame(va).equals(key_frame(kva))
    assert key_frame(te).equals(key_frame(kte))
    cols = (knames.index("discount_rate"), knames.index("inventory_start"))
    ytr, yva = tr[LABEL].to_numpy(float), va[LABEL].to_numpy(float)
    rows = []

    t0 = time.time()
    ols = LinearModel().fit(Xtr_ohe, ytr)
    p = ols.predict(Xva_ohe)
    rows.append(_val_row("OLS", {"kind": "linear"}, p, va, time.time() - t0))

    best = {}
    for kind, cls, grid in (("NW", "NW", NW_GRID), ("LL", "LL", LL_GRID)):
        cand = []
        for h in grid:
            t0 = time.time()
            m = KernelModel(cls, h, cols).fit(Ktr, ytr, ktr)
            p, _ = m.predict(Kva, kva)
            r = _val_row(kind, {"kind": cls, "h": h, "kernel_cols": list(cols)},
                         p, va, time.time() - t0)
            rows.append(r)
            cand.append((r["MAE"], h))
        best[kind] = min(cand)[1]

    gam_cand = {}
    for family in ("gaussian", "poisson"):
        cand = []
        for lam in GAM_LAMS:
            t0 = time.time()
            m = GAMModel(family=family, lam=lam).fit(Xtr, ytr)
            p = m.predict(Xva)
            r = _val_row(f"GAM-{family}", {"kind": "gam", "family": family, "lam": lam,
                                            "interaction": False}, p, va, time.time() - t0)
            rows.append(r)
            cand.append((r["MAE"], lam, m))
        best_mae, best_lam, best_model = min(cand, key=lambda z: z[0])
        gam_cand[family] = {"mae": best_mae, "lam": best_lam, "model": best_model}

    gam_family = min(gam_cand, key=lambda k: gam_cand[k]["mae"])
    gam_lam = float(gam_cand[gam_family]["lam"])
    gam_add_mae = float(gam_cand[gam_family]["mae"])
    t0 = time.time()
    gam_te = GAMModel(family=gam_family, lam=gam_lam, interaction=True).fit(Xtr, ytr)
    p_te = gam_te.predict(Xva)
    r_te = _val_row(f"GAM-{gam_family}-interaction",
                    {"kind": "gam", "family": gam_family, "lam": gam_lam,
                     "interaction": True}, p_te, va, time.time() - t0)
    rows.append(r_te)
    # Pre-specified parsimony rule: add the tensor term only for >=1% validation gain.
    use_interaction = bool(r_te["MAE"] < 0.99 * gam_add_mae)
    gam_spec = {"kind": "gam", "family": gam_family, "lam": gam_lam,
                "interaction": use_interaction, "n_splines": [8, 10, 8, 10]}
    gam_final = GAMModel(family=gam_family, lam=gam_lam, interaction=use_interaction).fit(Xtr, ytr)

    lgbm_cfg = [
        dict(n_estimators=1200, learning_rate=0.03, num_leaves=15, min_child_samples=20,
             subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0),
        dict(n_estimators=1200, learning_rate=0.03, num_leaves=31, min_child_samples=10,
             subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0),
    ]
    lgbm_rows = []
    for params in lgbm_cfg:
        t0 = time.time()
        m = LGBMModel(**params).fit(Xtr_ohe, ytr, Xva_ohe, yva)
        p = m.predict(Xva_ohe)
        r = _val_row("LightGBM", {"kind": "lgbm", "params": params,
                                  "n_estimators": m.best_iteration}, p, va, time.time() - t0)
        rows.append(r)
        lgbm_rows.append((r["MAE"], params, m.best_iteration))
    _, lgbm_params, lgbm_iter = min(lgbm_rows, key=lambda z: z[0])

    sel = pd.DataFrame(rows).sort_values("MAE")
    sel.to_csv(OUT / "selection_candidates.csv", index=False, encoding="utf-8-sig")

    config = {
        "assignment": 4,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": SEED,
        "n_boot": N_BOOT,
        "data": {
            "A_path": str(DATA_A.relative_to(DATA_A.parents[2])),
            "A_sha256": sha256(DATA_A),
            "B_path": str(DATA_B.relative_to(DATA_A.parents[2])),
            "B_sha256": sha256(DATA_B),
        },
        "label": LABEL,
        "secondary_label": "units_sold",
        "features": NUM + CAT,
        "categories": codes,
        "protocol": {
            "split": "time: train 120d / val 30d / test 30d",
            "selection": "validation overall MAE only; test not read",
            "gam_lam_grid": list(GAM_LAMS),
            "gam_interaction_rule": "select tensor only if val MAE improves >=1%",
            "nw_grid": list(NW_GRID),
            "ll_grid": list(LL_GRID),
            "bootstrap": "day-cluster pooled-row, 1000 draws",
        },
        "selected": {
            "ols": {"kind": "linear"},
            "nw": {"kind": "NW", "h": best["NW"], "kernel_cols": list(cols)},
            "ll": {"kind": "LL", "h": best["LL"], "kernel_cols": list(cols)},
            "gam": gam_spec,
            "lgbm": {"kind": "lgbm", "params": lgbm_params,
                      "n_estimators": int(lgbm_iter)},
        },
        "validation": {
            "n_train": int(len(tr)), "n_val": int(len(va)),
            "n_a04_val": int((va.discount_rate == 0.4).sum()),
            "best": sel.iloc[0].to_dict(),
            "gam_family": gam_family,
            "gam_lam": gam_lam,
            "gam_additive_MAE": gam_add_mae,
            "gam_tensor_MAE": float(r_te["MAE"]),
            "gam_interaction_used": use_interaction,
            "selected_nw_h": best["NW"],
            "selected_ll_h": best["LL"],
            "selected_lgbm_iter": int(lgbm_iter),
        },
        "code_sha256": code_sha256(),
        "test_evaluated": False,
    }
    save_json(CONFIG, config)
    save_json(OUT / "gam_summary.json", gam_final.summary())
    print(sel[["model", "MAE", "RMSE", "Bias", "MAE_a04", "seconds"]].round(4).to_string(index=False))
    print("selected GAM", gam_spec, "NW h", best["NW"], "LL h", best["LL"],
          "LGBM iter", lgbm_iter)
    print("frozen config written", CONFIG)


if __name__ == "__main__":
    main()
