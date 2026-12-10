"""Prediction experiments: model comparison, ablations, sensitivity, bootstrap CI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CAT, LABEL, NUM, ROOT, build_matrices, load_valid_decisions, metrics, split_frames
from models import BlockKNN, GlobalGBM, KNN, KernelNW, Partition

OUT = ROOT / "experiments2"
(OUT / "tables").mkdir(parents=True, exist_ok=True)

d = load_valid_decisions()
tr, va, te = split_frames(d)
Xtr, Xva, Xte, feat_names = build_matrices(tr, va, te)
ytr, yva, yte = tr[LABEL].values, va[LABEL].values, te[LABEL].values
num_off = Xtr.shape[1] - len(NUM)
kcols = (num_off + 1, num_off + 2)

# reduced KNN: drop category and shelf-life (duplicated by SKU / slot)
CAT2 = ["store_id", "sku_id", "slot_key", "weekday_key", "weather"]
NUM2 = ["list_price", "discount_rate", "inventory_start"]
ohe2 = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[CAT2])
sc2 = StandardScaler().fit(tr[NUM2].astype(float))
X2tr = np.hstack([ohe2.transform(tr[CAT2]), sc2.transform(tr[NUM2].astype(float))])
X2va = np.hstack([ohe2.transform(va[CAT2]), sc2.transform(va[NUM2].astype(float))])
X2te = np.hstack([ohe2.transform(te[CAT2]), sc2.transform(te[NUM2].astype(float))])

rows = []


def record(name, family, params, pv, pt):
    mv, mt = metrics(yva, pv), metrics(yte, pt)
    rows.append({"model": name, "family": family, "params": params,
                 "val_MAE": mv["MAE"], "val_WAPE": mv["WAPE"],
                 "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_WAPE": mt["WAPE"]})
    return mv["MAE"], pt


def pred(model, family, X, df):
    if isinstance(model, BlockKNN):
        return model.predict(X, df)
    if family == "kernel":
        return model.predict(X, df)
    if family == "part":
        return model.predict(df)
    return model.predict(X)


best = {}
best_test = {}

# ---- global GBM
for leaves in (31, 63):
    m = GlobalGBM(n_estimators=400, learning_rate=0.05, num_leaves=leaves).fit(Xtr, ytr)
    v, t = record(f"GBM(leaves={leaves})", "gbm", f"leaves={leaves}", m.predict(Xva), m.predict(Xte))
    if "GBM" not in best or v < best["GBM"][0]:
        best["GBM"] = (v, m, f"leaves={leaves}")
        best_test["GBM"] = t

# ---- partitioning
for name, keys in {"PART(sku×slot×weekend)": ["sku_id", "slot_id", "is_weekend"],
                   "PART(sku×slot×discount)": ["sku_id", "slot_id", "discount_bin"],
                   "PART(sku×slot×inventory)": ["sku_id", "slot_id", "inv_bin"]}.items():
    if "inv_bin" in keys:
        q = tr["inventory_start"].quantile([1 / 3, 2 / 3]).values
        for f in (tr, va, te):
            f["inv_bin"] = pd.cut(f["inventory_start"], [-1, q[0], q[1], 1e9],
                                  labels=["low", "mid", "high"]).astype(str)
    m = Partition(keys).fit(tr, ytr)
    v, t = record(name, "part", ";".join(keys), pred(m, "part", Xva, va), pred(m, "part", Xte, te))
    if "PART" not in best or v < best["PART"][0]:
        best["PART"] = (v, m, name)
        best_test["PART"] = t

# ---- kernel (bandwidth extended; validation only decides)
for h in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5):
    m = KernelNW(h=h, cols=kcols).fit(Xtr, ytr, tr)
    v, t = record(f"KERNEL(h={h})", "kernel", f"h={h}", pred(m, "kernel", Xva, va), pred(m, "kernel", Xte, te))
    if "KERNEL" not in best or v < best["KERNEL"][0]:
        best["KERNEL"] = (v, m, f"h={h}")
        best_test["KERNEL"] = t

# ---- KNN variants
knn_rows = []
for k in (5, 10, 20, 50, 100):
    for w in ("uniform", "distance"):
        m = KNN(k=k, weights=w).fit(Xtr, ytr)
        v, t = record(f"KNN-all(k={k},{w})", "knn", f"k={k};w={w}", m.predict(Xva), m.predict(Xte))
        knn_rows.append({"variant": "all-35d", "k": k, "weights": w, "val_MAE": v, "test_MAE": metrics(yte, t)["MAE"]})
        if "KNN" not in best or v < best["KNN"][0]:
            best["KNN"] = (v, m, f"all-35d;k={k};{w}")
            best_test["KNN"] = t

for k in (10, 20, 50):
    m = KNeighborsRegressor(n_neighbors=k, weights="uniform", n_jobs=-1).fit(X2tr, ytr)
    v, t = record(f"KNN-reduced(k={k})", "knn", f"k={k};reduced", m.predict(X2va), m.predict(X2te))
    knn_rows.append({"variant": "reduced-26d", "k": k, "weights": "uniform", "val_MAE": v,
                     "test_MAE": metrics(yte, t)["MAE"]})
    if v < best["KNN"][0]:
        best["KNN"] = (v, m, f"reduced;k={k}")
        best_test["KNN"] = t

for k in (10, 20, 50):
    m = BlockKNN(k=k, cols=kcols).fit(Xtr, ytr, tr)
    v, t = record(f"KNN-block(k={k})", "knn", f"k={k};block", pred(m, "knn", Xva, va), pred(m, "knn", Xte, te))
    knn_rows.append({"variant": "block-2d", "k": k, "weights": "uniform", "val_MAE": v,
                     "test_MAE": metrics(yte, t)["MAE"]})
    if v < best["KNN"][0]:
        best["KNN"] = (v, m, f"block;k={k}")
        best_test["KNN"] = t

res = pd.DataFrame(rows).sort_values("val_MAE")
res.to_csv(OUT / "results_all.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(knn_rows).to_csv(OUT / "knn_ablation.csv", index=False, encoding="utf-8-sig")

# best local by VALIDATION (fixes test-set selection)
local_fams = ["PART", "KERNEL", "KNN"]
best_local = min(local_fams, key=lambda f: best[f][0])
main = []
for fam in ("GBM", "PART", "KERNEL", "KNN"):
    v, m, p = best[fam]
    mt = metrics(yte, best_test[fam])
    main.append({"model": fam, "config": p, "val_MAE": v, "test_MAE": mt["MAE"],
                 "test_RMSE": mt["RMSE"], "test_WAPE": mt["WAPE"]})
main = pd.DataFrame(main).sort_values("val_MAE")
main.to_csv(OUT / "tables" / "main_results.csv", index=False, encoding="utf-8-sig")

pred_gbm = best["GBM"][1].predict(Xte)
if best_local == "KNN" and best["KNN"][2].startswith("reduced"):
    pred_loc = best["KNN"][1].predict(X2te)
else:
    loc_family = {"PART": "part", "KERNEL": "kernel", "KNN": "knn"}[best_local]
    pred_loc = pred(best[best_local][1], loc_family, Xte, te)

# ---- group errors (GBM vs validation-selected local model)
grp = []
base = te[["date", "store_id", "sku_id", "slot_id"]].copy()
base["pred_gbm"], base["pred_loc"] = pred_gbm, pred_loc
for key in ("sku_id", "store_id", "slot_id"):
    for val, g in base.groupby(key):
        for nm, col in (("GBM", "pred_gbm"), (best_local, "pred_loc")):
            mm = metrics(te.loc[g.index, LABEL].values, g[col].values)
            grp.append({"group_by": key, "group": str(val), "model": nm, **mm})
pd.DataFrame(grp).to_csv(OUT / "group_errors.csv", index=False, encoding="utf-8-sig")

# ---- paired bootstrap by business day (GBM - local MAE difference)
err = pd.DataFrame({"date": te["date"].values,
                    "ae_gbm": np.abs(pred_gbm - yte),
                    "ae_loc": np.abs(pred_loc - yte)}).groupby("date").mean()
diff = (err.ae_gbm - err.ae_loc).values
rng = np.random.default_rng(2024)
boot = [float(np.mean(rng.choice(diff, len(diff), replace=True))) for _ in range(2000)]
boot = np.array(boot)
ci = [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)]
boot_res = {"local_model": best_local, "mean_mae_diff_gbm_minus_local": round(float(diff.mean()), 3),
            "ci95": ci, "n_days": int(len(diff)),
            "note": "positive means GBM has larger absolute error on that day"}
json.dump(boot_res, open(OUT / "bootstrap.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ---- sample size
samp = []
for days in (30, 60, 90, 120):
    sub = tr[tr.date <= sorted(tr.date.unique())[days - 1]]
    idx = tr.index.isin(sub.index)
    Xs, ys = Xtr[idx], ytr[idx]
    for fam in ("GBM", "PART", "KERNEL", "KNN"):
        import copy
        mm = copy.deepcopy(best[fam][1])
        fam_l = {"GBM": "gbm", "PART": "part", "KERNEL": "kernel", "KNN": "knn"}[fam]
        if fam_l in ("gbm", "knn") and fam != "KNN":
            mm.fit(Xs, ys)
            pt = mm.predict(Xte)
        elif fam == "KNN" and best["KNN"][2].startswith("block"):
            mm.fit(Xs, ys, sub)
            pt = mm.predict(Xte, te)
        elif fam == "KNN" and best["KNN"][2].startswith("reduced"):
            mm.fit(np.hstack([ohe2.transform(sub[CAT2]), sc2.transform(sub[NUM2].astype(float))]), ys)
            pt = mm.predict(X2te)
        elif fam == "KNN":
            mm.fit(Xs, ys)
            pt = mm.predict(Xte)
        elif fam == "PART":
            mm.fit(sub, ys)
            pt = mm.predict(te)
        else:
            mm.fit(Xs, ys, sub)
            pt = mm.predict(Xte, te)
        mt = metrics(yte, pt)
        samp.append({"train_days": days, "n_train": int(len(sub)), "model": fam,
                     "test_MAE": mt["MAE"], "test_WAPE": mt["WAPE"]})
pd.DataFrame(samp).to_csv(OUT / "sample_size.csv", index=False, encoding="utf-8-sig")

# ---- label robustness
rob = []
for fam in ("GBM", "PART", "KERNEL", "KNN"):
    import copy
    mm = copy.deepcopy(best[fam][1])
    fam_l = {"GBM": "gbm", "PART": "part", "KERNEL": "kernel", "KNN": "knn"}[fam]
    ys_tr, ys_te = tr["units_sold"].values, te["units_sold"].values
    if fam == "GBM":
        mm.fit(Xtr, ys_tr); pt = mm.predict(Xte)
    elif fam == "PART":
        mm.fit(tr, ys_tr); pt = mm.predict(te)
    elif fam == "KERNEL":
        mm.fit(Xtr, ys_tr, tr); pt = mm.predict(Xte, te)
    elif best["KNN"][2].startswith("block"):
        mm.fit(Xtr, ys_tr, tr); pt = mm.predict(Xte, te)
    elif best["KNN"][2].startswith("reduced"):
        mm.fit(X2tr, ys_tr); pt = mm.predict(X2te)
    else:
        mm.fit(Xtr, ys_tr); pt = mm.predict(Xte)
    mt = metrics(ys_te, pt)
    rob.append({"label": "units_sold", "model": fam, "test_MAE": mt["MAE"], "test_WAPE": mt["WAPE"]})
pd.DataFrame(rob).to_csv(OUT / "label_robustness.csv", index=False, encoding="utf-8-sig")

pd.DataFrame({"date": te["date"].values, "y": yte, "pred_gbm": pred_gbm,
              "pred_local": pred_loc, "local_model": best_local}).to_csv(
    OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")

summary = {"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
           "n_features": int(Xtr.shape[1]), "best_local_by_val": best_local,
           "main": main.to_dict(orient="records"), "bootstrap": boot_res,
           "label_mean_train": round(float(ytr.mean()), 3), "label_mean_test": round(float(yte.mean()), 3)}
json.dump(summary, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(main.to_string(index=False))
print("\nbest local by val:", best_local, "| val MAE:",
      {k: round(best[k][0], 3) for k in ("PART", "KERNEL", "KNN")})
print("\nbootstrap:", boot_res)
print("\nKNN ablation:\n", pd.DataFrame(knn_rows).to_string(index=False))
print("\nSample size:\n", pd.DataFrame(samp).to_string(index=False))
print("\nLabel robustness:\n", pd.DataFrame(rob).to_string(index=False))
