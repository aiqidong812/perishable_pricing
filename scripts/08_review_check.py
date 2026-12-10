"""Re-check the review's key claims against the local deliverables."""
import json
import numpy as np
import pandas as pd

CSV = "perishable_pricing/data/processed/bakery_pricing_log.csv"
df = pd.read_csv(CSV, encoding="utf-8-sig")
out = {}

# P1: is profit == revenue - constant?
g = df.groupby(["date", "store_id", "sku_id"])
unit_cost = g["unit_cost"].first()
inv0 = df[df.slot_id == 1].set_index(["date", "store_id", "sku_id"])["inventory_start"]
cost_total = g[["cogs", "waste_cost"]].sum().sum(axis=1)
prod_cost = unit_cost * inv0
out["P1_max_abs_dev_cost"] = float((cost_total - prod_cost).abs().max())
out["P1_profit_minus_rev_const"] = float(
    (g["profit"].sum() - (g["revenue"].sum() - prod_cost)).abs().max()
)

# P2: shelf-life remaining uniqueness per (sku, slot)
out["P2_max_unique_tau_per_sku_slot"] = int(
    df.groupby(["sku_id", "slot_id"])["shelf_life_remaining_h"].nunique().max()
)
out["P2_expired_total"] = int(df.expired_units.sum())
out["P2_waste_total"] = int(df.waste_units.sum())
out["P2_expired_share"] = round(float(df.expired_units.sum() / df.waste_units.sum()), 4)

# P3: missing columns
out["P3_has_heuristic_action"] = "heuristic_action" in df.columns
out["P3_has_daily_shock"] = "daily_shock" in df.columns
out["P3_prob_values"] = {str(k): int(v) for k, v in df.action_prob.value_counts().items()}

# P10: margin-floor violations in the log
out["P10_rows_price_below_cost"] = int((df.price < df.unit_cost).sum())
out["P10_rows_negative_profit"] = int((df.profit < 0).sum())
out["P10_min_price_cost_ratio"] = round(float((df.price / df.unit_cost).min()), 4)

# P17: slot shares
out["P17_slot_share_real"] = [0.1774, 0.3387, 0.3374, 0.0250, 0.0348, 0.0826, 0.0041]
valid = df[df.action_valid == 1]
sim = valid.groupby("slot_id")["units_sold"].sum()
sim = (sim / sim.sum()).round(4).tolist()
out["P17_slot_share_sim"] = sim

# P18 / summary consistency
summ = json.load(open("perishable_pricing/data/processed/sim_summary.json", encoding="utf-8"))
out["P18_summary_units_produced"] = summ.get("units_produced")
out["P18_summary_waste_rate"] = summ.get("waste_rate")
out["P18_summary_stockout_share"] = summ.get("stockout_row_share")
out["P18_actual_produced"] = int(df.loc[df.slot_id == 1, "inventory_start"].sum())
out["P18_actual_stockout_valid"] = round(float(valid.stockout_flag.mean()), 4)

# W8 / W9 / W11 / P19 on raw data
fr = pd.read_csv("perishable_pricing/data/raw/french_bakery.csv")
out["W8_items_per_ticket_rows"] = round(float(len(fr) / fr.ticket_number.nunique()), 3)
out["W8_units_per_ticket"] = round(float(fr.quantity.sum() / fr.ticket_number.nunique()), 3)
out["W9_price_min"] = float(fr.unit_price.min())
out["W9_price_max"] = float(fr.unit_price.max())
out["W9_price_p1"] = float(fr.unit_price.quantile(0.01))
out["W9_price_p99"] = float(fr.unit_price.quantile(0.99))
out["W9_rows_price_zero"] = int((fr.unit_price == 0).sum())
out["W9_rows_price_above_7"] = int((fr.unit_price > 7).sum())

st = pd.read_csv("perishable_pricing/data/raw/store_daily.csv")
st["produced"] = st.sales_qntty + st.waste
by_store = st.groupby("store_name").apply(
    lambda x: x.waste.sum() / x.produced.sum(), include_groups=False
)
out["P19_waste_rate_by_store_aggregate"] = {k: round(float(v), 4) for k, v in by_store.items()}
out["P19_waste_rate_by_store_rowmean"] = {
    k: round(float(v), 4) for k, v in st.groupby("store_name")["waste"].apply(
        lambda s: (s / (st.loc[s.index, "produced"])).mean()
    ).items()
}
cv_store = st.groupby(["store_name", "item_id"])["sales_qntty"].agg(["mean", "std"])
cv_store["cv"] = cv_store["std"] / cv_store["mean"]
out["W11_cv_single_store_mean"] = round(float(cv_store.cv.mean()), 4)
out["W11_cv_pooled_mean"] = round(float(
    st.groupby("item_id")["sales_qntty"].agg(["mean", "std"]).assign(
        cv=lambda d: d["std"] / d["mean"])["cv"].mean()), 4)
out["P18_raw_max_cv"] = round(float(cv_store.cv.max()), 4)

# P4: elasticity with log vs log1p, and with latent mean
def design(d):
    cols, names = [np.ones(len(d))], ["const"]
    cols.append(np.log(d.price.values)); names.append("log_price")
    cols.append(np.log1p(d.demand_forecast.values)); names.append("log_forecast")
    for sku in sorted(d.sku_id.unique())[1:]:
        cols.append((d.sku_id.values == sku).astype(float)); names.append(f"sku_{sku}")
    cols.append((d.store_id.values == "S2").astype(float)); names.append("store_S2")
    for s in sorted(d.slot_id.unique())[1:]:
        cols.append((d.slot_id.values == s).astype(float)); names.append(f"slot_{s}")
    for w in ["cloudy", "rainy"]:
        cols.append((d.weather.values == w).astype(float)); names.append(f"weather_{w}")
    for wd in sorted(d.weekday.unique())[1:]:
        cols.append((d.weekday.values == wd).astype(float)); names.append(f"dow_{wd}")
    return np.column_stack(cols), names

def coef(d, y):
    X, names = design(d)
    b = np.linalg.pinv(X.T @ X) @ X.T @ y
    return float(b[names.index("log_price")])

d = valid.copy()
out["P4_elasticity_log1p"] = round(coef(d, np.log1p(d.demand_realized.values)), 3)
out["P4_elasticity_log"] = round(coef(d, np.log(d.demand_realized.values)), 3)
out["P4_elasticity_latent_log"] = round(coef(d, np.log(d.demand_mean_latent.values)), 3)
out["P4_elasticity_log1p_sold"] = round(coef(d, np.log1p(d.units_sold.values)), 3)

print(json.dumps(out, ensure_ascii=False, indent=2))
with open("perishable_pricing/data/processed/review_check.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
