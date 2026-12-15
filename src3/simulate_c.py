"""
Data version C of the synthetic bakery markdown-pricing log (assignment 3).

Copy of `src3/simulate_replication.py` (frozen data B, seed 20250601) with the
P2 design changes recorded in `reports3/dataset_c_design.md`:

1. split 120/30/30 -> 100/30/50 days (test window 50 days, same 180-day calendar);
2. SKU SAN cost_ratio 0.42 -> 0.36 (so a=0.4 is feasible at a 5% margin floor);
3. MARGIN_MIN 0.15 -> 0.05 (so CAK/SOU/TOA also reach a=0.4: 8/8 SKUs feasible).

RNG seed, output paths and directory creation are C-specific; the demand model,
behaviour-policy weights, epsilon (0.15), discount grid, calendar and random
draw order are otherwise unchanged. The exact diff is recorded in
`reports3/dataset_c_sim_diff.md`. This file never writes to the A/B data paths.

Generate a calibrated synthetic markdown-pricing log for fresh bakery products.

Design
------
* Demand shape (time-of-day, weekday, SKU concentration) is calibrated on the
  French bakery transaction log (234,005 lines).
* Waste level / demand dispersion are calibrated on the two-store daily panel
  (3,249 store-SKU-day rows, 13.03% waste rate, mean CV 0.336).
* Price response uses a constant-elasticity form with category-level
  elasticities taken from the perishable-pricing literature (assumption).
* Shelf life is a hard constraint: stock expires during the day and is scrapped.
* Prices are chosen by a documented behaviour policy with epsilon exploration,
  so the log carries action probabilities (usable for off-policy evaluation).

Output: one row per store x SKU x day x slot (2 x 8 x 180 x 7 = 20,160).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG_SEED = 20260701
OUT_CSV = "data/processed/version_c/bakery_pricing_log_C_seed20260701.csv"
OUT_PARAMS = "experiments3/results/version_c/sim_params_seed20260701.json"
OUT_SUMMARY = "experiments3/results/version_c/sim_summary_seed20260701.json"

# guard: this generator must never write to the frozen data A or B paths
_FROZEN = {
    Path("data/processed/bakery_pricing_log.csv").resolve(),
    Path("data/processed/bakery_pricing_log_seed20250601.csv").resolve(),
}
if Path(OUT_CSV).resolve() in _FROZEN:
    raise SystemExit("refusing to overwrite frozen data A or B")
for _p in (OUT_CSV, OUT_PARAMS, OUT_SUMMARY):
    Path(_p).parent.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RNG_SEED)

# ----------------------------------------------------------------------------
# 1. Calendar and exogenous variables
# ----------------------------------------------------------------------------
START = pd.Timestamp("2024-03-01")
N_DAYS = 180
dates = pd.date_range(START, periods=N_DAYS, freq="D")
day_index = np.arange(1, N_DAYS + 1)
split = np.where(day_index <= 100, "train", np.where(day_index <= 130, "val", "test"))

# month-anchored seasonal factor (spring/summer bakery demand)
anchor_month = np.array([3, 4, 5, 6, 7, 8], dtype=float)
anchor_factor = np.array([1.02, 1.03, 1.00, 0.97, 0.93, 0.92])
month_frac = dates.month + (dates.day - 1) / dates.days_in_month
season = np.interp(month_frac, anchor_month, anchor_factor)

# weather: shared city-level Markov chain
states = ["sunny", "cloudy", "rainy"]
trans = {
    "sunny": [0.62, 0.28, 0.10],
    "cloudy": [0.35, 0.45, 0.20],
    "rainy": [0.25, 0.45, 0.30],
}
weather, w = [], "sunny"
for _ in range(N_DAYS):
    weather.append(w)
    w = rng.choice(states, p=trans[w])
weather = np.array(weather)
WF = {"sunny": 1.02, "cloudy": 0.97, "rainy": 0.86}
weather_factor = np.array([WF[w] for w in weather])

# temperature: monthly mean + noise
month_temp = {3: 9.0, 4: 13.0, 5: 18.0, 6: 23.0, 7: 27.0, 8: 26.0}
temp = np.array([month_temp[m] for m in dates.month]) + rng.normal(0, 2.0, N_DAYS)

# weekday factor: empirical shares x7, winsorised to [0.85, 1.45], renormalised
raw_dow = np.array([0.931, 0.826, 0.616, 0.875, 0.938, 1.197, 1.624])  # Mon..Sun
dow_factor = np.clip(raw_dow, 0.85, 1.45)
dow_factor = dow_factor * (7.0 / dow_factor.sum())

# ----------------------------------------------------------------------------
# 2. Product catalogue
# ----------------------------------------------------------------------------
SKUS = [
    # id, name, category, list price (CNY), cost ratio, shelf life (h), base daily demand
    ("BAG",  "法棍",       "面包",   8.0, 0.34, 12, 55),
    ("CRO",  "可颂",       "酥点",   7.0, 0.32, 24, 42),
    ("TOA",  "吐司",       "面包",  15.0, 0.37, 48, 26),
    ("SOU",  "欧包",       "面包",  22.0, 0.36, 48, 18),
    ("DAN",  "丹麦",       "酥点",   9.0, 0.33, 24, 30),
    ("BGL",  "贝果",       "面包",   6.0, 0.30, 24, 34),
    ("SAN",  "三明治",     "三明治", 12.0, 0.36,  8, 38),
    ("CAK",  "蛋糕切块",   "蛋糕",  18.0, 0.35, 36, 22),
]
ELAST = {"面包": 1.60, "酥点": 1.90, "三明治": 2.20, "蛋糕": 1.50}

# slots: 2-hour blocks, opening 07:00-21:00
SLOTS = [(1, 7, 9), (2, 9, 11), (3, 11, 13), (4, 13, 15),
         (5, 15, 17), (6, 17, 19), (7, 19, 21)]
raw_slot = np.array([0.177, 0.339, 0.337, 0.025, 0.034, 0.083, 0.004])
slot_share = 0.5 * raw_slot + 0.5 * (1.0 / len(SLOTS))
slot_share = slot_share / slot_share.sum()

DISCOUNTS = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
EPSILON = 0.15
NB_DISPERSION = 12.0          # negative-binomial shape -> CV ~ 0.33 at mu=30
DAILY_SHOCK_SIGMA = 0.10
PROD_NOISE_SIGMA = 0.18
MARGIN_MIN = 0.05          # gross-margin floor used for action masking (C: 0.15 -> 0.05)

stores = [("S1", 1.00), ("S2", 0.87)]

params = {
    "version": "C",
    "design_changes": [
        "split 120/30/30 -> 100/30/50 days",
        "SAN cost_ratio 0.42 -> 0.36",
        "MARGIN_MIN 0.15 -> 0.05",
    ],
    "seed": RNG_SEED,
    "n_days": N_DAYS,
    "date_start": str(START.date()),
    "date_end": str(dates[-1].date()),
    "stores": [{"id": s, "demand_factor": f} for s, f in stores],
    "skus": [
        {"sku_id": s[0], "name": s[1], "category": s[2], "list_price": s[3],
         "cost_ratio": s[4], "shelf_life_hours": s[5], "base_daily_demand": s[6],
         "elasticity": ELAST[s[2]] if s[0] not in ("SOU",) else 1.75}
        for s in SKUS
    ],
    "slots": [{"slot_id": a, "start": b, "end": c, "demand_share": round(float(slot_share[i]), 4)}
              for i, (a, b, c) in enumerate(SLOTS)],
    "discount_grid": DISCOUNTS.tolist(),
    "behaviour_policy": {"epsilon": EPSILON, "urgency_threshold": 0.30,
                         "urgency_weight": 0.55, "stock_pressure_weight": 0.12,
                         "grid": DISCOUNTS.tolist()},
    "demand_model": {
        "form": "NB(mu, k=12) with mu = base*store*slot_share*dow*season*weather*shock*price_effect",
        "elasticity_by_category": ELAST,
        "promo_visibility_lift": 0.12,
        "daily_shock_sigma": DAILY_SHOCK_SIGMA,
        "production_noise_sigma": PROD_NOISE_SIGMA,
        "production_safety_range": [0.12, 0.38],
    },
    "waste_definition": "expired during day + unsold at close (no carry-over)",
    "margin_floor": MARGIN_MIN,
    "forecast_method": "expanding mean of prior days, prior fill on day 1",
}

# ----------------------------------------------------------------------------
# 3. Simulate
# ----------------------------------------------------------------------------
rows = []
inv_balance_violations = 0

for store_id, store_f in stores:
    for d_i, day in enumerate(dates):
        dow = day.dayofweek
        shock = float(np.exp(rng.normal(0, DAILY_SHOCK_SIGMA)))
        day_base_mult = store_f * dow_factor[dow] * season[d_i] * weather_factor[d_i] * shock

        for (sku, name, cat, list_price, cost_ratio, shelf, base) in SKUS:
            cost = round(list_price * cost_ratio, 2)
            eps = ELAST[cat] if sku != "SOU" else 1.75
            # stock that can be sold today given shelf life (slots fully inside life)
            usable = [i for i, (sid, sh, eh) in enumerate(SLOTS) if shelf - (sh - 7) > 0]
            window_share = float(slot_share[usable].sum())

            safety = rng.uniform(0.12, 0.38)
            prod_noise = float(np.exp(rng.normal(0, PROD_NOISE_SIGMA)))
            qty = base * store_f * dow_factor[dow] * season[d_i] * weather_factor[d_i] \
                * window_share * (1 + safety) * prod_noise
            inventory = int(max(round(qty), 0))

            for t, (slot_id, sh, eh) in enumerate(SLOTS):
                remain = shelf - (sh - 7)
                inv_start = inventory

                # expiry at the start of the slot (hard shelf-life constraint)
                expired = inv_start if remain <= 0 else 0
                available = inv_start - expired

                if available <= 0:
                    rows.append(dict(
                        date=day.date(), split=split[d_i], store_id=store_id, sku_id=sku,
                        sku_name=name, category=cat, shelf_life_hours=shelf,
                        slot_id=slot_id, slot_start=sh, slot_end=eh, weekday=dow + 1,
                        is_weekend=int(dow >= 5), weather=weather[d_i],
                        temperature_c=round(float(temp[d_i]), 1),
                        list_price=list_price, unit_cost=cost,
                        discount_rate=1.0, price=list_price, action_valid=0,
                        inventory_start=inv_start, shelf_life_remaining_h=max(remain, 0),
                        expired_units=expired, demand_mean_latent=0.0,
                        demand_realized=0, units_sold=0, lost_sales=0,
                        ending_inventory=0, waste_units=expired,
                        revenue=0.0, cogs=0.0, waste_cost=round(cost * expired, 2),
                        profit=-round(cost * expired, 2),
                        stockout_flag=0, censored_flag=0, demand_forecast=np.nan,
                        action_prob=1.0, heuristic_action=-1,
                        daily_shock=round(shock, 4),
                    ))
                    inventory = 0
                    continue

                # ---- behaviour policy (documented heuristic + exploration) ----
                urgency = 1.0 - max(remain, 0) / shelf
                expected_rest = base * day_base_mult * float(slot_share[t:].sum())
                pressure = available / max(expected_rest, 1.0)
                urgency_term = np.clip((urgency - 0.30) / 0.70, 0.0, 1.0)
                pressure_term = np.clip(np.log(max(pressure, 1e-9)), 0.0, 1.5) / 1.5
                raw_d = 1.0 - 0.55 * urgency_term - 0.12 * pressure_term
                raw_d = float(np.clip(raw_d, 0.4, 1.0))
                feasible = [j for j in range(len(DISCOUNTS))
                            if round(list_price * DISCOUNTS[j], 1) >= cost * (1 + MARGIN_MIN)]
                nearest = int(min(feasible, key=lambda j: abs(DISCOUNTS[j] - raw_d)))
                if rng.random() < EPSILON:
                    action = int(rng.choice(feasible))
                else:
                    action = nearest
                disc = float(DISCOUNTS[action])
                prob = (1 - EPSILON) * (1.0 if action == nearest else 0.0) + EPSILON / len(feasible)
                price = round(list_price * disc, 1)

                # ---- demand ----
                mu = base * day_base_mult * float(slot_share[t])
                mu *= (price / list_price) ** (-eps)
                mu *= 1.0 + 0.12 * (1.0 - disc)
                mu = float(max(mu, 1e-6))
                p_nb = NB_DISPERSION / (NB_DISPERSION + mu)
                demand = int(rng.negative_binomial(NB_DISPERSION, p_nb))

                sold = int(min(demand, available))
                lost = int(max(demand - available, 0))
                ending = int(available - sold)
                waste = int(expired + (ending if t == len(SLOTS) - 1 else 0))
                waste_cost = cost * waste
                revenue = price * sold
                cogs = cost * sold
                profit = revenue - cogs - waste_cost

                rows.append(dict(
                    date=day.date(), split=split[d_i], store_id=store_id, sku_id=sku,
                    sku_name=name, category=cat, shelf_life_hours=shelf,
                    slot_id=slot_id, slot_start=sh, slot_end=eh, weekday=dow + 1,
                    is_weekend=int(dow >= 5), weather=weather[d_i],
                    temperature_c=round(float(temp[d_i]), 1),
                    list_price=list_price, unit_cost=cost,
                    discount_rate=disc, price=price, action_valid=1,
                    inventory_start=inv_start, shelf_life_remaining_h=max(remain, 0),
                    expired_units=expired, demand_mean_latent=round(mu, 3),
                    demand_realized=demand, units_sold=sold, lost_sales=lost,
                    ending_inventory=ending, waste_units=waste,
                    revenue=round(revenue, 2), cogs=round(cogs, 2),
                    waste_cost=round(waste_cost, 2), profit=round(profit, 2),
                    stockout_flag=int(available > 0 and ending == 0),
                    censored_flag=int(demand > available),
                    demand_forecast=np.nan,
                    action_prob=round(prob, 4), heuristic_action=nearest,
                    daily_shock=round(shock, 4),
                ))

                if inv_start != sold + ending + expired:
                    inv_balance_violations += 1
                inventory = ending

df = pd.DataFrame(rows)

# ----------------------------------------------------------------------------
# 4. Leakage-free demand forecast: expanding mean of prior days, day-1 prior fill
# ----------------------------------------------------------------------------
df = df.sort_values(["store_id", "sku_id", "slot_id", "date"]).reset_index(drop=True)
g = df.groupby(["store_id", "sku_id", "slot_id"], sort=False)["units_sold"]
df["demand_forecast"] = g.transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
base_map = {s[0]: s[6] for s in SKUS}
prior = df["sku_id"].map(base_map) * df["slot_id"].map(lambda k: float(slot_share[k - 1]))
df["demand_forecast"] = df["demand_forecast"].fillna(prior).round(2)
df = df.sort_values(["date", "store_id", "sku_id", "slot_id"]).reset_index(drop=True)

df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

summary = {
    "rows": int(len(df)),
    "columns": int(df.shape[1]),
    "stores": int(df["store_id"].nunique()),
    "skus": int(df["sku_id"].nunique()),
    "days": int(df["date"].nunique()),
    "slots_per_day": int(df["slot_id"].nunique()),
    "rows_train": int((df.split == "train").sum()),
    "rows_val": int((df.split == "val").sum()),
    "rows_test": int((df.split == "test").sum()),
    "rows_action_valid": int(df.action_valid.sum()),
    "inv_balance_violations": int(inv_balance_violations),
    "total_revenue": round(float(df.revenue.sum()), 2),
    "total_profit": round(float(df.profit.sum()), 2),
    "total_cost": round(float((df.cogs + df.waste_cost).sum()), 2),
    "units_sold": int(df.units_sold.sum()),
    "units_expired": int(df.expired_units.sum()),
    "units_waste": int(df.waste_units.sum()),
    "units_produced": int(df.loc[df.slot_id == 1, "inventory_start"].sum()),
    "waste_rate": None,
    "gross_margin": round(float(df.profit.sum() / max(df.revenue.sum(), 1e-9)), 4),
    "stockout_row_share_all": round(float(df.stockout_flag.mean()), 4),
    "censored_share_all": round(float(df.censored_flag.mean()), 4),
}
produced = int(df.loc[df.slot_id == 1, "inventory_start"].sum())
summary["units_produced"] = produced
summary["waste_rate"] = round(float(summary["units_waste"] / max(produced, 1)), 4)
summary["stockout_row_share_valid"] = round(float(df.loc[df.action_valid == 1, "stockout_flag"].mean()), 4)
summary["censored_share_valid"] = round(float(df.loc[df.action_valid == 1, "censored_flag"].mean()), 4)

with open(OUT_PARAMS, "w", encoding="utf-8") as f:
    json.dump(params, f, ensure_ascii=False, indent=2)
with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\ncolumns:", list(df.columns))
print("\ndiscount distribution:\n", df.loc[df.action_valid == 1, "discount_rate"].value_counts(normalize=True).sort_index().round(3).to_string())
