"""Phase 3 minimal OPE benchmark on the frozen B log.

The evaluation unit is a SKU-day trajectory. IPS/SNIPS/DR use the product of
logged behaviour probabilities over the day. DM and Kernel-DM are row-level
outcome-regression plug-ins at logged states; they are deliberately naive
baselines because they do not roll the target inventory forward.

True values come from ``replay.py`` with B's initial inventory and exogenous
variables fixed and 200 demand replications.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .replay import (
    B_LOG,
    B_PARAMS,
    DISCOUNTS,
    DOW,
    SLOT_SHARE,
    WEATHER_F,
    feasible_actions,
    nearest_feasible,
    season_factor,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments3/results/ope_validation"
TRUE_CSV = OUT / "phase2_policy_values_b_conditional.csv"
TARGET_EPS = 0.10
BEHAVIOR_EPS = 0.15
N_BOOT = 500
SEED = 20260717
POLICIES = ("behavior", "fixed_09", "time_rule", "dynamic")


def _rule(policy: str, row) -> Tuple[List[int], int, float]:
    feasible = feasible_actions(float(row.list_price), float(row.unit_cost))
    if policy == "fixed_09":
        target = 0.9
    elif policy == "time_rule":
        target = [1.0, 1.0, 0.95, 0.9, 0.8, 0.7, 0.6][int(row.slot_id) - 1]
    elif policy == "dynamic":
        pressure = float(row.available) / max(float(row.forecast_rest), 1.0)
        urgency = 1.0 - max(float(row.shelf_life_remaining_h), 0.0) / float(row.shelf_life_hours)
        ut = np.clip((urgency - 0.25) / 0.75, 0.0, 1.0)
        pt = np.clip(np.log(max(pressure, 1e-9)), 0.0, 1.5) / 1.5
        target = float(np.clip(1.0 - 0.50 * ut - 0.28 * pt, 0.4, 1.0))
    elif policy == "behavior":
        urgency = 1.0 - max(float(row.shelf_life_remaining_h), 0.0) / float(row.shelf_life_hours)
        expected_rest = float(row.base_daily_demand) * float(row.day_mult) * float(
            SLOT_SHARE[int(row.slot_id) - 1:].sum()
        )
        pressure = float(row.available) / max(expected_rest, 1.0)
        ut = np.clip((urgency - 0.30) / 0.70, 0.0, 1.0)
        pt = np.clip(np.log(max(pressure, 1e-9)), 0.0, 1.5) / 1.5
        target = float(np.clip(1.0 - 0.55 * ut - 0.12 * pt, 0.4, 1.0))
    else:
        raise ValueError(policy)
    return feasible, nearest_feasible(target, feasible), target


def _policy_probs(df: pd.DataFrame, policy: str) -> np.ndarray:
    eps = BEHAVIOR_EPS if policy == "behavior" else TARGET_EPS
    p = np.zeros((len(df), len(DISCOUNTS)), dtype=float)
    for i, row in enumerate(df.itertuples(index=False)):
        feasible, rule, _ = _rule(policy, row)
        p[i, feasible] = eps / len(feasible)
        p[i, rule] += 1.0 - eps
    return p


def _base_frame(log: pd.DataFrame) -> pd.DataFrame:
    d = log.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["date", "store_id", "sku_id", "slot_id"]).reset_index(drop=True)
    d["available"] = d["inventory_start"] - d["expired_units"]
    d["forecast_rest"] = d.groupby(["date", "store_id", "sku_id"], sort=False)["demand_forecast"].transform(
        lambda s: s[::-1].cumsum()[::-1]
    )
    d["urgency"] = 1.0 - d["shelf_life_remaining_h"].clip(lower=0) / d["shelf_life_hours"]
    d["inv_per_forecast"] = d["available"] / (d["forecast_rest"] + 1.0)
    d["discount_idx"] = d["discount_rate"].map(lambda x: int(np.argmin(np.abs(DISCOUNTS - x))))
    d["price_ratio"] = d["price"] / d["list_price"]
    d["log_forecast"] = np.log1p(d["demand_forecast"].clip(lower=0))
    params = json.loads(B_PARAMS.read_text(encoding="utf-8"))
    sku = {s["sku_id"]: s for s in params["skus"]}
    store = {s["id"]: s["demand_factor"] for s in params["stores"]}
    d["base_daily_demand"] = d["sku_id"].map({k: v["base_daily_demand"] for k, v in sku.items()})
    d["day_mult"] = (
        d["store_id"].map(store)
        * d["weekday"].map(lambda w: float(DOW[int(w) - 1]))
        * d["date"].map(season_factor)
        * d["weather"].map(WEATHER_F)
        * d["daily_shock"]
    )
    return d


def _feature_frame(d: pd.DataFrame, action_idx: np.ndarray | None = None) -> pd.DataFrame:
    num = [
        "inventory_start", "available", "shelf_life_remaining_h", "slot_id",
        "list_price", "unit_cost", "weekday", "is_weekend", "temperature_c",
        "demand_forecast", "forecast_rest", "urgency", "inv_per_forecast",
        "log_forecast",
    ]
    out = d[num].astype(float).copy()
    if action_idx is None:
        out["discount_idx"] = d["discount_idx"].astype(float)
        out["price_ratio"] = d["price_ratio"].astype(float)
    else:
        out["discount_idx"] = action_idx.astype(float)
        out["price_ratio"] = DISCOUNTS[action_idx]
    out["store_S2"] = (d["store_id"] == "S2").astype(float)
    out["weekend"] = d["is_weekend"].astype(float)
    for w in ("sunny", "cloudy", "rainy"):
        out[f"weather_{w}"] = (d["weather"] == w).astype(float)
    for sku in ("BAG", "CRO", "TOA", "SOU", "DAN", "BGL", "SAN", "CAK"):
        out[f"sku_{sku}"] = (d["sku_id"] == sku).astype(float)
    return out


def _row_model(train: pd.DataFrame):
    x = _feature_frame(train).to_numpy(dtype=float)
    y = train["profit"].to_numpy(dtype=float)
    m = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=25, l2_regularization=1.0, random_state=SEED,
    )
    m.fit(x, y)
    return m


def _kernel_model(train: pd.DataFrame):
    x = _feature_frame(train).to_numpy(dtype=float)
    y = train["profit"].to_numpy(dtype=float)
    m = make_pipeline(
        StandardScaler(),
        Nystroem(gamma=0.08, n_components=300, random_state=SEED),
        Ridge(alpha=1.0),
    )
    m.fit(x, y)
    return m


def _dm_episode_values(model, test: pd.DataFrame, policy: str) -> pd.Series:
    valid = test[test["action_valid"] == 1].copy()
    probs = _policy_probs(valid, policy)
    pred = np.full(probs.shape, np.nan)
    for j in range(len(DISCOUNTS)):
        rows = np.flatnonzero(probs[:, j] > 0)
        if len(rows) == 0:
            continue
        sub = valid.iloc[rows]
        x = _feature_frame(sub, action_idx=np.full(len(sub), j)).to_numpy(dtype=float)
        pred[rows, j] = model.predict(x)
    expected = np.nansum(probs * pred, axis=1)
    valid["_exp"] = expected
    ep = valid.groupby(["date", "store_id", "sku_id"], sort=True)["_exp"].sum()
    invalid = test[test["action_valid"] == 0].groupby(["date", "store_id", "sku_id"], sort=True)["profit"].sum()
    return ep.add(invalid, fill_value=0.0)


def _episode_table(log: pd.DataFrame, policy: str, split: str = "test") -> pd.DataFrame:
    data = log[log["split"] == split].copy() if split != "not_test" else log[log["split"] != "test"].copy()
    valid = data[data["action_valid"] == 1].copy()
    if policy == "behavior":
        valid["_target_prob"] = valid["action_prob"]
    else:
        probs = _policy_probs(valid, policy)
        valid["_target_prob"] = probs[np.arange(len(valid)), valid["discount_idx"].to_numpy(dtype=int)]
    tp_map = valid.set_index(valid.index)["_target_prob"]
    out = []
    for (date, store, sku), g in data.groupby(["date", "store_id", "sku_id"], sort=True):
        g = g.sort_values("slot_id")
        v = g[g["action_valid"] == 1]
        if policy == "behavior" or len(v) == 0:
            w = 1.0
        else:
            w = float(np.prod(tp_map.loc[v.index].to_numpy() / v["action_prob"].to_numpy()))
        out.append(dict(
            date=date, store_id=store, sku_id=sku, G=float(g["profit"].sum()),
            w=float(w), n_valid=int(g["action_valid"].sum()),
            min_behavior_prob=float(g.loc[g["action_valid"] == 1, "action_prob"].min())
            if (g["action_valid"] == 1).any() else 1.0,
        ))
    return pd.DataFrame(out)


def _episode_initial(log: pd.DataFrame, episodes: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    first = log[log["slot_id"] == 1][[
        "date", "store_id", "sku_id", "inventory_start", "list_price", "unit_cost",
        "shelf_life_hours", "weekday", "is_weekend", "temperature_c", "weather",
        "demand_forecast", "forecast_rest",
    ]].copy()
    first = first.merge(episodes[["date", "store_id", "sku_id", "G"]], on=["date", "store_id", "sku_id"])
    x = first[["inventory_start", "list_price", "unit_cost", "shelf_life_hours", "weekday",
               "is_weekend", "temperature_c", "demand_forecast", "forecast_rest"]].astype(float).copy()
    x["store_S2"] = (first["store_id"] == "S2").astype(float)
    for w in ("sunny", "cloudy", "rainy"):
        x[f"weather_{w}"] = (first["weather"] == w).astype(float)
    for sku in ("BAG", "CRO", "TOA", "SOU", "DAN", "BGL", "SAN", "CAK"):
        x[f"sku_{sku}"] = (first["sku_id"] == sku).astype(float)
    return x, first


def _bootstrap(ep: pd.DataFrame, est: Dict[str, np.ndarray], n_boot: int = N_BOOT) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    dates = np.array(sorted(ep["date"].unique()))
    out = {k: [] for k in est}
    date_arr = ep["date"].to_numpy()
    for _ in range(n_boot):
        pick = rng.choice(dates, size=len(dates), replace=True)
        idx = np.concatenate([np.flatnonzero(date_arr == d) for d in pick])
        for k, v in est.items():
            out[k].append(float(np.mean(v[idx])))
    return {k: np.array(v) for k, v in out.items()}


def _support(ep: pd.DataFrame) -> dict:
    w = ep["w"].to_numpy(dtype=float)
    ess = float(np.sum(w) ** 2 / np.sum(w ** 2))
    return {
        "n_episodes": int(len(ep)),
        "ess": ess,
        "ess_frac": ess / len(ep),
        "min_w": float(w.min()),
        "median_w": float(np.median(w)),
        "p95_w": float(np.quantile(w, 0.95)),
        "max_w": float(w.max()),
        "frac_w_gt_10": float(np.mean(w > 10)),
        "frac_w_gt_100": float(np.mean(w > 100)),
        "min_behavior_prob": float(ep["min_behavior_prob"].min()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(B_LOG, encoding="utf-8-sig", parse_dates=["date"])
    d = _base_frame(raw)
    train = d[(d["split"] != "test") & (d["action_valid"] == 1)].copy()
    test = d[d["split"] == "test"].copy()
    true = pd.read_csv(TRUE_CSV)
    true_map = dict(zip(true["policy"], true["mean_profit"]))
    row_model = _row_model(train)
    kernel_model = _kernel_model(train)

    base_rows = []
    boot_rows = []
    episode_frames = []
    support = {}
    for policy in POLICIES:
        ep = _episode_table(d, policy)
        g = ep["G"].to_numpy(dtype=float)
        w = ep["w"].to_numpy(dtype=float)
        dm = _dm_episode_values(row_model, test, policy)
        kdm = _dm_episode_values(kernel_model, test, policy)
        ep = ep.merge(dm.rename("dm"), on=["date", "store_id", "sku_id"], how="left")
        ep = ep.merge(kdm.rename("kernel_dm"), on=["date", "store_id", "sku_id"], how="left")
        ep["dm"] = ep["dm"].fillna(0.0)
        ep["kernel_dm"] = ep["kernel_dm"].fillna(0.0)

        # DR baseline: initial-state return, fit on train+val behavior episodes.
        train_ep = _episode_table(d, policy, split="not_test")
        x_tr, _ = _episode_initial(d[d["split"] != "test"], train_ep)
        y_tr = train_ep["G"].to_numpy(dtype=float)
        base = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0, random_state=SEED,
        ).fit(x_tr.to_numpy(dtype=float), y_tr)
        x_te, meta_te = _episode_initial(d[d["split"] == "test"], ep)
        m_hat = base.predict(x_te.to_numpy(dtype=float))
        meta_te = meta_te.copy()
        meta_te["m_hat"] = m_hat
        ep = ep.merge(meta_te[["date", "store_id", "sku_id", "m_hat"]], on=["date", "store_id", "sku_id"])
        ep["dr"] = ep["m_hat"] + w * (ep["G"] - ep["m_hat"])
        ep["policy"] = policy
        episode_frames.append(ep)
        support[policy] = _support(ep)
        valid_test = test[test["action_valid"] == 1].copy()
        pmat = _policy_probs(valid_test, policy)
        logged_idx = valid_test["discount_idx"].to_numpy(dtype=int)
        rule_idx = np.array([_rule(policy, r)[1] for r in valid_test.itertuples(index=False)])
        tp_logged = pmat[np.arange(len(valid_test)), logged_idx]
        if policy == "behavior":
            tp_logged = valid_test["action_prob"].to_numpy(dtype=float)
        support[policy].update({
            "n_valid_rows": int(len(valid_test)),
            "rule_match_share": float(np.mean(rule_idx == logged_idx)),
            "min_target_prob_logged": float(np.min(tp_logged)),
            "median_target_prob_logged": float(np.median(tp_logged)),
            "share_target_prob_lt_0.05": float(np.mean(tp_logged < 0.05)),
        })

        n_ep = len(ep)
        naive = float(np.mean(g) * n_ep)
        ips = float(np.mean(w * g) * n_ep)
        snips = float(np.sum(w * g) / np.sum(w) * n_ep)
        dm_mean = float(ep["dm"].mean() * n_ep)
        kdm_mean = float(ep["kernel_dm"].mean() * n_ep)
        dr = float(ep["dr"].mean() * n_ep)
        vectors = {
            "IPS": w * g * n_ep,
            "SNIPS_num": w * g * n_ep,
            "SNIPS_den": w,
            "DM": ep["dm"].to_numpy(dtype=float) * n_ep,
            "KernelDM": ep["kernel_dm"].to_numpy(dtype=float) * n_ep,
            "DR": ep["dr"].to_numpy(dtype=float) * n_ep,
            "Naive": np.full(len(ep), naive),
        }
        boot = _bootstrap(ep, vectors)
        tval = float(true_map[policy])

        def stats(point: float, b: np.ndarray) -> dict:
            lo, hi = np.quantile(b, [0.025, 0.975])
            return {
                "estimate": point,
                "bootstrap_mean": float(b.mean()),
                "bootstrap_se": float(b.std(ddof=1)),
                "bias_vs_true": float(b.mean() - tval),
                "rmse_vs_true": float(np.sqrt(np.mean((b - tval) ** 2))),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "coverage": bool(lo <= tval <= hi),
            }

        snips_boot = boot["SNIPS_num"] / boot["SNIPS_den"]
        estimates = {
            "IPS": stats(ips, boot["IPS"]),
            "SNIPS": stats(snips, snips_boot),
            "DM": stats(dm_mean, boot["DM"]),
            "KernelDM": stats(kdm_mean, boot["KernelDM"]),
            "DR": stats(dr, boot["DR"]),
            "Naive": stats(naive, boot["Naive"]),
        }
        row = {
            "policy": policy, "true_value": tval, "observed_G": naive,
            "ips": ips, "snips": snips, "dm": dm_mean, "kernel_dm": kdm_mean, "dr": dr,
            "naive": naive,
            "ess": support[policy]["ess"], "ess_frac": support[policy]["ess_frac"],
            "max_w": support[policy]["max_w"],
        }
        base_rows.append(row)
        for name, s in estimates.items():
            boot_rows.append({"policy": policy, "estimator": name, **s})

    pd.DataFrame(base_rows).to_csv(OUT / "ope_estimates.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / "ope_bootstrap.csv", index=False)
    pd.concat(episode_frames, ignore_index=True).to_csv(OUT / "ope_episode_values.csv", index=False)

    pols = [r["policy"] for r in base_rows]
    true_vals = [r["true_value"] for r in base_rows]
    true_rank = [pols[i] for i in np.argsort(true_vals)[::-1]]
    ranking = {}
    key_map = {"IPS": "ips", "SNIPS": "snips", "DM": "dm", "KernelDM": "kernel_dm", "DR": "dr", "Naive": "naive"}
    for name in ("IPS", "SNIPS", "DM", "KernelDM", "DR", "Naive"):
        est = [r[key_map[name]] for r in base_rows]
        est_rank = [pols[i] for i in np.argsort(est)[::-1]]
        rho = spearmanr(true_vals, est).statistic
        constant = bool(np.allclose(est, est[0]))
        ranking[name] = {
            "estimated_order": est_rank, "true_order": true_rank,
            "top1_correct": None if constant else bool(est_rank[0] == true_rank[0]),
            "spearman": None if constant or not np.isfinite(rho) else float(rho),
            "constant_estimate": constant,
        }

    diag = {
        "evaluation_split": "test",
        "n_dates": int(pd.concat(episode_frames)["date"].nunique()),
        "n_episodes": int(len(pd.concat(episode_frames)) / len(POLICIES)),
        "n_bootstrap": N_BOOT,
        "true_source": str(TRUE_CSV.relative_to(ROOT)),
        "true_values": {k: float(v) for k, v in true_map.items()},
        "ranking": ranking,
        "support": support,
        "notes": [
            "IPS/SNIPS/DR are trajectory (SKU-day) estimators.",
            "DM and KernelDM are row-level plug-ins at logged states and do not roll the target inventory forward; treat them as naive baselines.",
            "DR baseline is an initial-state return model trained on train+val; the correction uses trajectory IPS weights.",
            "Bootstrap resamples the 30 test dates as clusters.",
            "C (the changed-parameter simulator) is not present in the repository, so no independent C check is reported.",
        ],
    }
    (OUT / "ope_diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(base_rows).round(2).to_string(index=False))
    print(pd.DataFrame(boot_rows).round(2).to_string(index=False))
    print(json.dumps(ranking, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
