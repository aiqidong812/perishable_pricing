"""B3/B4: state-consistent 30-day pricing replay with rolling forecasts.

Differences from the frozen ``src4/replay_gam.py``:

* every policy maintains its own history of simulated ``units_sold``;
* ``demand_forecast`` at day t is the expanding mean of that policy's sales
  on days < t, initialized from the pre-test log (train + validation);
* the same initial history, model parameters, candidate actions and common
  random numbers are used for every policy;
* the environment may use ``demand_mean_latent`` to generate demand, but the
  policy feature matrix never contains it.

The old frozen result file is read only for a seed=7 comparison.  New output
goes to ``experiments4/results/replay_v2``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import nbinom, t as t_dist

from src4.data import LABEL, design, design_ohe, make_codes, prepare
from src4.models import GAMModel

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments4" / "results"
OUT = RES / "replay_v2"
OUT.mkdir(parents=True, exist_ok=True)

PARAMS = json.loads((ROOT / "data" / "processed" / "sim_params.json").read_text(encoding="utf-8"))
BASE = {s["sku_id"]: s["base_daily_demand"] for s in PARAMS["skus"]}
EPS = {s["sku_id"]: s["elasticity"] for s in PARAMS["skus"]}
SHARE = {s["slot_id"]: s["demand_share"] for s in PARAMS["slots"]}
KAPPA, K_DISP, MARGIN = 0.12, 12.0, 0.15
DISCOUNTS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
POLICIES = ["tiered_rule", "guardrail_gam", "guardrail_lgbm", "status_quo",
            "logged", "myopic_gam", "myopic_lgbm"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def price_term(a: float, sku: str) -> float:
    return (a ** (-EPS[sku])) * (1 + KAPPA * (1 - a))


def feasible_discounts(row) -> list[float]:
    return [a for a in DISCOUNTS if round(row["list_price"] * a, 1) >= row["unit_cost"] * (1 + MARGIN)] or [1.0]


class History:
    """Per-policy prior-day sales history, keyed by (store, sku, slot)."""

    def __init__(self, initial: dict[tuple, tuple[float, int]], prior: dict[tuple, float]):
        self.total = {k: float(v[0]) for k, v in initial.items()}
        self.count = {k: int(v[1]) for k, v in initial.items()}
        self.prior = dict(prior)

    def forecast(self, key: tuple) -> float:
        c = self.count.get(key, 0)
        if c <= 0:
            return float(self.prior.get(key, 1.0))
        return float(self.total[key] / c)

    def append(self, key: tuple, value: float) -> None:
        self.total[key] = self.total.get(key, 0.0) + float(value)
        self.count[key] = self.count.get(key, 0) + 1


def initial_history(allrows: pd.DataFrame) -> tuple[dict, dict]:
    pre = allrows[allrows["split"] != "test"].copy()
    g = pre.groupby(["store_id", "sku_id", "slot_id"], dropna=False)["units_sold"]
    initial = {(str(k[0]), str(k[1]), int(k[2])): (float(v), int(n))
               for k, v, n in zip(g.sum().index, g.sum().values, g.count().values)}
    prior = {}
    for store in sorted(allrows["store_id"].astype(str).unique()):
        for sku in sorted(allrows["sku_id"].astype(str).unique()):
            for slot in sorted(allrows["slot_id"].astype(int).unique()):
                prior[(store, sku, slot)] = float(BASE[sku] * SHARE[slot])
    return initial, prior


def build_models():
    allrows, valid, tr, va, te = prepare()
    codes = make_codes(tr)
    Xtr_gam, _ = design(tr, codes)
    ytr = tr[LABEL].to_numpy(float)
    gam = GAMModel(family="poisson", lam=100.0, interaction=False,
                   n_splines=(8, 10, 8, 10)).fit(Xtr_gam, ytr)

    Xtr_ohe, _, _, ohe, _ = design_ohe(tr, va, te)
    lgbm = LGBMRegressor(
        objective="regression_l1", n_estimators=201, learning_rate=0.03,
        num_leaves=31, min_child_samples=10, subsample=0.9,
        colsample_bytree=0.9, reg_lambda=1.0, random_state=20261218,
        n_jobs=2, verbose=-1,
    ).fit(Xtr_ohe, ytr)

    full_test = allrows[allrows["split"] == "test"].copy().reset_index(drop=True)
    Xfull_gam, _ = design(full_test, codes)
    Xfull_ohe = np.column_stack([
        full_test[["discount_rate", "inventory_start", "shelf_life_remaining_h", "demand_forecast"]].astype(float).to_numpy(),
        ohe.transform(full_test[["sku_id", "store_id", "slot_id", "is_weekend", "weather"]]),
    ])
    return allrows, valid, tr, va, te, full_test, Xfull_gam, Xfull_ohe, gam, lgbm


def make_mu(valid: pd.DataFrame):
    v = valid.copy()
    v["_pt"] = [price_term(a, s) for a, s in zip(v["discount_rate"], v["sku_id"])]
    v["_f"] = v["demand_mean_latent"] / (
        v["sku_id"].map(BASE) * v["slot_id"].astype(int).map(SHARE) * v["_pt"])
    factor = v.groupby(["date", "store_id"])["_f"].median().to_dict()
    fallback = v.groupby("store_id")["_f"].median().to_dict()

    def mu_for(row, a: float) -> float:
        if int(row["action_valid"]) == 1 and float(row["demand_mean_latent"]) > 0:
            a_log = float(row["discount_rate"])
            return float(row["demand_mean_latent"]) * price_term(a, row["sku_id"]) / price_term(a_log, row["sku_id"])
        f = factor.get((row["date"], row["store_id"]), fallback.get(row["store_id"], 1.0))
        return float(f * BASE[row["sku_id"]] * SHARE[int(row["slot_id"])] * price_term(a, row["sku_id"]))
    return mu_for


def choose_action(policy: str, row, idx: int, inv: int, avail: int, init_inv: int,
                  forecast: float, base_gam: np.ndarray, base_ohe: np.ndarray,
                  gam: GAMModel, lgbm: LGBMRegressor) -> tuple[float, float]:
    slot = int(row["slot_id"])
    cands = feasible_discounts(row)
    if policy == "logged":
        return (float(row["discount_rate"]) if int(row["action_valid"]) == 1 else 1.0), np.nan
    if policy == "status_quo":
        return (0.8 if slot >= 6 else 1.0), np.nan
    if policy == "tiered_rule":
        if slot <= 5:
            return 1.0, np.nan
        ratio = inv / max(init_inv, 1)
        if slot == 6:
            target = 0.7 if ratio > 0.4 else (0.8 if ratio >= 0.2 else 0.9)
        else:
            target = 0.5 if ratio > 0.4 else (0.7 if ratio >= 0.2 else 0.8)
        valid_ge = [a for a in cands if a >= target - 1e-9]
        return (min(valid_ge) if valid_ge else min(cands)), np.nan
    if policy in ("guardrail_gam", "guardrail_lgbm") and slot <= 5:
        return 1.0, np.nan

    use_gam = policy in ("myopic_gam", "guardrail_gam")
    base = base_gam if use_gam else base_ohe
    M = np.tile(base, (len(cands), 1))
    M[:, 0] = cands
    M[:, 1] = float(inv)
    M[:, 3] = float(forecast)
    preds = gam.predict(M) if use_gam else np.clip(lgbm.predict(M), 0, None)
    best_a, best_v, best_p = 1.0, -1e18, np.nan
    for a, pred in zip(cands, preds):
        val = min(float(pred), avail) * (round(row["list_price"] * a, 1) - row["unit_cost"])
        if val > best_v:
            best_a, best_v, best_p = a, val, float(pred)
    return best_a, best_p


def run_replay(seed: int, models, keep_decisions: bool = False):
    allrows, valid, tr, va, te, full_test, Xfull_gam, Xfull_ohe, gam, lgbm = models
    mu_for = make_mu(valid)
    initial, prior = initial_history(allrows)
    keys = full_test[["date", "store_id", "sku_id", "slot_id"]].astype(str).agg("|".join, axis=1)
    rng = np.random.default_rng(seed)
    u = pd.Series(rng.random(len(full_test)), index=keys).groupby(level=0).first()

    summaries, decisions, daily = [], [], []
    dates = sorted(full_test["date"].astype(str).unique())
    for policy in POLICIES:
        hist = History(initial, prior)
        profit = revenue = cogs = waste_cost = 0.0
        sold_u = waste_u = lost_u = prod_u = 0
        n_dec = 0
        disc_sum = 0.0
        disc_counts = {a: 0 for a in DISCOUNTS}
        stockout_events = 0
        day_rows = []

        for date in dates:
            day = full_test[full_test["date"].astype(str) == date]
            day_profit = day_rev = day_cogs = day_waste_cost = 0.0
            day_sold = day_lost = day_waste = 0
            day_stockout = 0
            pending = []  # (key, sold) appended only after the whole day
            for (store, sku), g in day.groupby(["store_id", "sku_id"], sort=False):
                g = g.sort_values("slot_id", key=lambda s: s.astype(int))
                init_inv = int(g.iloc[0]["inventory_start"])
                inv = init_inv
                prod_u += inv
                cost, listp = float(g.iloc[0]["unit_cost"]), float(g.iloc[0]["list_price"])
                for pos, (idx, row) in enumerate(g.iterrows()):
                    slot = int(row["slot_id"])
                    key = (str(store), str(sku), slot)
                    forecast = hist.forecast(key)
                    inv_before = inv
                    remain = float(row["shelf_life_remaining_h"])
                    expired = inv if remain <= 0 else 0
                    avail = inv - expired
                    if avail <= 0:
                        waste_u += expired
                        waste_cost += cost * expired
                        profit -= cost * expired
                        day_waste += expired
                        day_waste_cost += cost * expired
                        day_profit -= cost * expired
                        inv = 0
                        pending.append((key, 0.0))
                        if keep_decisions:
                            decisions.append({
                                "seed": seed, "date": date, "store_id": store, "sku_id": sku,
                                "slot_id": slot, "policy": policy, "action_valid": int(row["action_valid"]),
                                "inventory_start": int(inv_before), "available": 0, "forecast": forecast,
                                "chosen_discount": np.nan, "pred_demand": np.nan,
                                "demand_realized": 0, "units_sold": 0, "lost_sales": 0,
                                "waste_units": int(expired), "price": np.nan, "profit": -cost * expired,
                                "stockout": 0, "expired_units": int(expired),
                            })
                        continue

                    base_gam = Xfull_gam[idx].copy()
                    base_ohe = Xfull_ohe[idx].copy()
                    a, pred = choose_action(policy, row, idx, inv, avail, init_inv, forecast,
                                            base_gam, base_ohe, gam, lgbm)
                    price = round(listp * a, 1)
                    mu = max(mu_for(row, a), 1e-6)
                    uu = float(u.loc[f"{date}|{store}|{sku}|{slot}"])
                    demand = max(int(nbinom.ppf(uu, K_DISP, K_DISP / (K_DISP + mu))), 0)
                    sold = min(demand, avail)
                    ending = avail - sold
                    waste = expired + (ending if pos == len(g) - 1 else 0)
                    p = price * sold - cost * sold - cost * waste
                    profit += p
                    revenue += price * sold
                    cogs += cost * sold
                    waste_cost += cost * waste
                    sold_u += sold
                    waste_u += waste
                    lost = max(demand - avail, 0)
                    lost_u += lost
                    if demand > avail:
                        stockout_events += 1
                        day_stockout += 1
                    n_dec += 1
                    disc_sum += a
                    disc_counts[a] = disc_counts.get(a, 0) + 1
                    day_profit += p
                    day_rev += price * sold
                    day_cogs += cost * sold
                    day_waste_cost += cost * waste
                    day_sold += sold
                    day_lost += lost
                    day_waste += waste
                    inv = ending
                    pending.append((key, sold))
                    if keep_decisions:
                        decisions.append({
                            "seed": seed, "date": date, "store_id": store, "sku_id": sku,
                            "slot_id": slot, "policy": policy, "action_valid": int(row["action_valid"]),
                            "inventory_start": int(inv_before), "available": int(avail),
                            "forecast": forecast, "chosen_discount": a, "pred_demand": pred,
                            "demand_realized": demand, "units_sold": sold, "lost_sales": lost,
                            "waste_units": int(waste), "price": price, "profit": p,
                            "stockout": int(demand > avail), "expired_units": int(expired),
                        })
            # Prior-day forecast only: append after all slots of this date.
            for key, sold in pending:
                hist.append(key, sold)
            day_rows.append({
                "seed": seed, "policy": policy, "date": date,
                "profit": day_profit, "revenue": day_rev, "cogs": day_cogs,
                "waste_cost": day_waste_cost, "sold_units": day_sold,
                "lost_units": day_lost, "waste_units": day_waste,
                "stockout_events": day_stockout,
            })

        summaries.append({
            "seed": seed, "policy": policy, "profit": profit, "revenue": revenue,
            "cogs": cogs, "waste_cost": waste_cost, "implied_cost": revenue - profit,
            "mean_discount": disc_sum / max(n_dec, 1),
            "waste_rate": waste_u / max(prod_u, 1), "waste_units": waste_u,
            "sold_units": sold_u, "lost_units": lost_u,
            "stockout_rate": lost_u / max(sold_u + lost_u, 1),
            "stockout_events": stockout_events,
            "gross_margin": (revenue - cogs) / max(revenue, 1e-9),
            "net_margin": profit / max(revenue, 1e-9),
            "n_decisions": n_dec, "prod_units": prod_u,
            "discount_counts_json": json.dumps({str(k): int(v) for k, v in disc_counts.items()}, ensure_ascii=False),
        })
        daily.extend(day_rows)

    sdf = pd.DataFrame(summaries)
    sq = float(sdf.loc[sdf.policy == "status_quo", "profit"].iloc[0])
    sdf["diff_vs_status_quo"] = sdf["profit"] - sq
    assert (sdf["implied_cost"] - 57434.4).abs().max() < 0.25, "Cost conservation violated!"
    sdf = sdf.sort_values("profit", ascending=False).reset_index(drop=True)
    return sdf, pd.DataFrame(decisions), pd.DataFrame(daily)


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def ci(values) -> tuple[float, float, float, float]:
    a = np.asarray(values, float)
    n = len(a)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else float("nan")
    if n > 1:
        half = float(t_dist.ppf(0.975, n - 1) * sd / np.sqrt(n))
    else:
        half = float("nan")
    return m, sd, m - half, m + half


def paired_summary(df: pd.DataFrame, base_policy: str, target_policy: str) -> dict:
    p = df.pivot(index="seed", columns="policy", values="profit")
    d = (p[target_policy] - p[base_policy]).dropna()
    m, sd, lo, hi = ci(d)
    return {"comparison": f"{target_policy} - {base_policy}", "n": int(len(d)),
            "mean_diff": m, "sd_diff": sd, "ci_low": lo, "ci_high": hi,
            "win_rate": float((d > 0).mean())}


def write_config(seeds: list[int], tag: str):
    cfg = {
        "experiment": "B3/B4 state-consistent rolling-forecast replay",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "tag": tag,
        "seeds": seeds,
        "policies": POLICIES,
        "data": {
            "A_path": str(ROOT / "data" / "processed" / "bakery_pricing_log.csv"),
            "A_sha256": sha(ROOT / "data" / "processed" / "bakery_pricing_log.csv"),
        },
        "model": {
            "gam": {"family": "poisson", "lam": 100.0, "interaction": False, "n_splines": [8, 10, 8, 10]},
            "lgbm": {"n_estimators": 201, "learning_rate": 0.03, "num_leaves": 31,
                     "min_child_samples": 10, "subsample": 0.9, "colsample_bytree": 0.9,
                     "reg_lambda": 1.0, "random_state": 20261218},
        },
        "forecast": {
            "method": "per-policy expanding mean of prior-day simulated units_sold",
            "initialization": "all pre-test rows (train + validation), grouped by store/sku/slot",
            "window": "expanding, min_periods=1",
            "missing": "base_daily_demand * slot_share prior",
            "same_day_sales": "appended only after the date is complete; not visible to same-day decisions",
            "not_used": ["demand_realized", "demand_mean_latent"],
        },
        "crn": "one u per (date, store, sku, slot) per seed; identical across policies",
        "command": "python -m src4.replay_v2 --seeds " + ",".join(map(str, seeds)) + " --tag " + tag,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    (OUT / f"replay_config_{tag}.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="7", help="e.g. 7 or 1-50")
    ap.add_argument("--tag", default="seed7")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    models = build_models()
    all_sum, decisions7, all_daily = [], None, []
    for seed in seeds:
        print(f"\n=== seed {seed} ===")
        s, d, daily = run_replay(seed, models, keep_decisions=(len(seeds) == 1 or seed == 7))
        all_sum.append(s)
        all_daily.append(daily)
        if seed == 7:
            decisions7 = d
        print(s[["policy", "profit", "waste_rate", "sold_units", "lost_units", "mean_discount"]].round(4).to_string(index=False))
    sums = pd.concat(all_sum, ignore_index=True)
    daily_all = pd.concat(all_daily, ignore_index=True)
    write_config(seeds, args.tag)

    if len(seeds) == 1:
        sums.to_csv(OUT / "replay_v2_single.csv", index=False, encoding="utf-8-sig")
        daily_all.to_csv(OUT / "daily_v2_single.csv", index=False, encoding="utf-8-sig")
        if decisions7 is not None:
            decisions7.to_csv(OUT / "decisions_v2_single.csv", index=False, encoding="utf-8-sig")
        old = pd.read_csv(RES / "gam_replay_results.csv", encoding="utf-8-sig")
        comp = old[["policy", "profit"]].rename(columns={"profit": "old_profit"}).merge(
            sums[["policy", "profit", "diff_vs_status_quo", "waste_rate", "sold_units", "lost_units"]]
            .rename(columns={"profit": "new_profit"}), on="policy", how="outer")
        comp["new_minus_old"] = comp["new_profit"] - comp["old_profit"]
        comp.to_csv(OUT / "seed7_old_vs_new.csv", index=False, encoding="utf-8-sig")
        print("\nOLD vs NEW seed=7\n", comp.round(3).to_string(index=False))
    else:
        sums.to_csv(OUT / "replay_v2_multiseed.csv", index=False, encoding="utf-8-sig")
        daily_all.to_csv(OUT / "daily_v2_multiseed.csv", index=False, encoding="utf-8-sig")
        if decisions7 is not None:
            decisions7.to_csv(OUT / "decisions_v2_seed7.csv", index=False, encoding="utf-8-sig")
        # Rank per seed, then summary.
        rank = sums.copy()
        rank["rank"] = rank.groupby("seed")["profit"].rank(ascending=False, method="min").astype(int)
        rank.to_csv(OUT / "rank_stability.csv", index=False, encoding="utf-8-sig")
        rows = []
        for pol in POLICIES:
            z = sums[sums.policy == pol]
            m, sd, lo, hi = ci(z["profit"])
            r1 = int((rank[rank.policy == pol]["rank"] == 1).sum())
            rows.append({
                "policy": pol, "n_seeds": int(len(z)),
                "profit_mean": m, "profit_sd": sd, "profit_ci_low": lo, "profit_ci_high": hi,
                "profit_min": float(z["profit"].min()), "profit_max": float(z["profit"].max()),
                "rank1_count": r1, "rank1_rate": r1 / len(z),
                "mean_rank": float(rank[rank.policy == pol]["rank"].mean()),
                "waste_rate_mean": float(z["waste_rate"].mean()),
                "sold_units_mean": float(z["sold_units"].mean()),
                "lost_units_mean": float(z["lost_units"].mean()),
                "stockout_rate_mean": float(z["stockout_rate"].mean()),
                "gross_margin_mean": float(z["gross_margin"].mean()),
                "net_margin_mean": float(z["net_margin"].mean()),
                "mean_discount_mean": float(z["mean_discount"].mean()),
            })
        summ = pd.DataFrame(rows).sort_values("profit_mean", ascending=False).reset_index(drop=True)
        summ.to_csv(OUT / "replay_v2_summary.csv", index=False, encoding="utf-8-sig")
        pairs = []
        for target in POLICIES:
            if target != "status_quo":
                pairs.append(paired_summary(sums, "status_quo", target))
            if target not in ("guardrail_lgbm", "status_quo"):
                pairs.append(paired_summary(sums, "guardrail_lgbm", target))
        pairs.append(paired_summary(sums, "tiered_rule", "guardrail_gam"))
        pd.DataFrame(pairs).to_csv(OUT / "replay_v2_pairwise.csv", index=False, encoding="utf-8-sig")

        # Extreme seeds: min/max total profit, plus the worst day from daily data.
        ext = []
        for pol in POLICIES:
            z = sums[sums.policy == pol]
            for label, row in (("min", z.loc[z["profit"].idxmin()]), ("max", z.loc[z["profit"].idxmax()])):
                dd = daily_all[(daily_all.policy == pol) & (daily_all.seed == row["seed"])]
                worst = dd.loc[dd["profit"].idxmin()] if len(dd) else None
                ext.append({
                    "policy": pol, "extreme": label, "seed": int(row["seed"]),
                    "profit": float(row["profit"]),
                    "worst_date": None if worst is None else str(worst["date"]),
                    "worst_day_profit": None if worst is None else float(worst["profit"]),
                })
        pd.DataFrame(ext).to_csv(OUT / "extreme_seeds.csv", index=False, encoding="utf-8-sig")
        print("\nSUMMARY\n", summ.round(3).to_string(index=False))
        print("\nPAIRWISE\n", pd.DataFrame(pairs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
