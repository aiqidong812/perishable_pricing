"""B6: link prediction errors to discount choices and operating metrics.

No model is refit for the error tables; the fixed-state choice probe refits the
same frozen GAM/LightGBM only to compare their actions on identical states.
All outputs are descriptive, not causal policy effects.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src4.replay_v2 import build_models, choose_action

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments4" / "results"
OUT = RES / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def error_tables():
    p = pd.read_csv(RES / "test_predictions.csv", encoding="utf-8-sig")
    y = p["demand_realized"].to_numpy(float)
    rows = []
    for m in ("GAM", "LightGBM", "OLS", "NW", "LL"):
        e = p[f"pred_{m}"].to_numpy(float) - y
        ae = np.abs(e)
        rows.append({
            "model": m, "n": len(p), "MAE": float(ae.mean()),
            "RMSE": float(np.sqrt(np.mean(e ** 2))), "Bias": float(e.mean()),
            "p90_abs": float(np.quantile(ae, .90)), "p95_abs": float(np.quantile(ae, .95)),
            "p99_abs": float(np.quantile(ae, .99)), "max_abs": float(ae.max()),
            "n_gt5": int((ae > 5).sum()), "n_gt10": int((ae > 10).sum()),
        })
    err = pd.DataFrame(rows)
    err.to_csv(OUT / "error_quantiles.csv", index=False, encoding="utf-8-sig")

    by = []
    for m in ("GAM", "LightGBM"):
        e = p[f"pred_{m}"].to_numpy(float) - y
        for a in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            q = p[np.isclose(p["discount_rate"], a)]
            if len(q) == 0:
                continue
            ee = q[f"pred_{m}"].to_numpy(float) - q["demand_realized"].to_numpy(float)
            by.append({"model": m, "discount_rate": a, "n": len(q),
                       "MAE": float(np.abs(ee).mean()),
                       "RMSE": float(np.sqrt(np.mean(ee ** 2))),
                       "Bias": float(ee.mean()),
                       "p95_abs": float(np.quantile(np.abs(ee), .95)),
                       "max_abs": float(np.abs(ee).max())})
    pd.DataFrame(by).to_csv(OUT / "error_by_discount.csv", index=False, encoding="utf-8-sig")
    return err, pd.DataFrame(by)


def fixed_state_probe():
    models = build_models()
    allrows, valid, tr, va, te, full, Xg, Xo, gam, lgbm = models
    rows = []
    for idx, row in full.iterrows():
        if int(row["action_valid"]) != 1 or float(row["inventory_start"]) <= 0:
            continue
        inv = int(row["inventory_start"])
        avail = inv
        forecast = float(row["demand_forecast"])
        base_g = Xg[idx].copy()
        base_o = Xo[idx].copy()
        a_g, p_g = choose_action("myopic_gam", row, idx, inv, avail, inv, forecast,
                                base_g, base_o, gam, lgbm)
        a_l, p_l = choose_action("myopic_lgbm", row, idx, inv, avail, inv, forecast,
                                base_g, base_o, gam, lgbm)
        price_g = round(float(row["list_price"]) * a_g, 1)
        price_l = round(float(row["list_price"]) * a_l, 1)
        rows.append({
            "date": str(row["date"]), "store_id": str(row["store_id"]),
            "sku_id": str(row["sku_id"]), "slot_id": int(row["slot_id"]),
            "discount_original": float(row["discount_rate"]),
            "inventory_start": inv, "forecast": forecast,
            "actual_demand_original_action": float(row["demand_realized"]),
            "chosen_gam": float(a_g), "chosen_lgbm": float(a_l),
            "pred_gam": float(p_g), "pred_lgbm": float(p_l),
            "agree": bool(a_g == a_l),
            "abs_action_diff": abs(float(a_g) - float(a_l)),
            "price_gam": price_g, "price_lgbm": price_l,
            "model_margin_gam": float(min(p_g, avail) * (price_g - float(row["unit_cost"]))),
            "model_margin_lgbm": float(min(p_l, avail) * (price_l - float(row["unit_cost"]))),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "model_choice_probe.csv", index=False, encoding="utf-8-sig")
    summ = [{
        "n_states": int(len(df)),
        "disagreement_rate": float(1 - df["agree"].mean()),
        "n_disagree": int((~df["agree"]).sum()),
        "mean_abs_action_diff": float(df["abs_action_diff"].mean()),
        "mean_abs_action_diff_disagree": float(df.loc[~df["agree"], "abs_action_diff"].mean()) if (~df["agree"]).any() else 0.0,
        "mean_model_margin_diff": float((df["model_margin_gam"] - df["model_margin_lgbm"]).mean()),
        "mean_model_margin_diff_disagree": float((df.loc[~df["agree"], "model_margin_gam"] -
                                                   df.loc[~df["agree"], "model_margin_lgbm"]).mean()) if (~df["agree"]).any() else 0.0,
    }]
    pd.DataFrame(summ).to_csv(OUT / "model_choice_summary.csv", index=False, encoding="utf-8-sig")

    by_slot = df.groupby("slot_id").agg(
        n=("agree", "size"), disagreement_rate=("agree", lambda s: float(1 - s.mean())),
        mean_abs_action_diff=("abs_action_diff", "mean"),
        mean_margin_gam=("model_margin_gam", "mean"),
        mean_margin_lgbm=("model_margin_lgbm", "mean"),
    ).reset_index()
    by_slot["mean_margin_diff"] = by_slot["mean_margin_gam"] - by_slot["mean_margin_lgbm"]
    by_slot.to_csv(OUT / "model_choice_by_slot.csv", index=False, encoding="utf-8-sig")
    return df, pd.DataFrame(summ)


def policy_outcomes():
    s = pd.read_csv(RES / "replay_v2" / "replay_v2_single.csv", encoding="utf-8-sig")
    s.to_csv(OUT / "policy_outcomes_seed7.csv", index=False, encoding="utf-8-sig")
    # Accounting decomposition of the key GAM/LGBM comparison.
    g = s[s.policy == "guardrail_gam"].iloc[0]
    l = s[s.policy == "guardrail_lgbm"].iloc[0]
    sq = s[s.policy == "status_quo"].iloc[0]
    rows = []
    for name, x, y in [("guardrail_gam vs guardrail_lgbm", g, l),
                       ("guardrail_gam vs status_quo", g, sq)]:
        rows.append({
            "comparison": name,
            "profit_diff": float(x.profit - y.profit),
            "revenue_diff": float(x.revenue - y.revenue),
            "cogs_diff": float(x.cogs - y.cogs),
            "waste_cost_diff": float(x.waste_cost - y.waste_cost),
            "sold_units_diff": float(x.sold_units - y.sold_units),
            "waste_units_diff": float(x.waste_units - y.waste_units),
            "lost_units_diff": float(x.lost_units - y.lost_units),
            "stockout_rate_diff": float(x.stockout_rate - y.stockout_rate),
            "mean_discount_diff": float(x.mean_discount - y.mean_discount),
        })
    pd.DataFrame(rows).to_csv(OUT / "policy_outcome_decomposition.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows)


def replay_errors():
    d = pd.read_csv(RES / "replay_v2" / "decisions_v2_single.csv", encoding="utf-8-sig")
    d = d[d["pred_demand"].notna()].copy()
    d["signed_error"] = d["pred_demand"] - d["demand_realized"]
    d["abs_error"] = d["signed_error"].abs()
    g = d.groupby("policy").agg(
        n=("abs_error", "size"), MAE=("abs_error", "mean"),
        Bias=("signed_error", "mean"),
        p95_abs=("abs_error", lambda s: float(np.quantile(s, .95))),
        max_abs=("abs_error", "max"),
    ).reset_index()
    g.to_csv(OUT / "replay_prediction_errors.csv", index=False, encoding="utf-8-sig")
    by = d.groupby(["policy", "chosen_discount"]).agg(
        n=("abs_error", "size"), MAE=("abs_error", "mean"), Bias=("signed_error", "mean"),
    ).reset_index()
    by.to_csv(OUT / "replay_prediction_errors_by_discount.csv", index=False, encoding="utf-8-sig")
    return g, by


def main():
    err, by = error_tables()
    probe, probe_sum = fixed_state_probe()
    pol = policy_outcomes()
    rep, rep_by = replay_errors()
    summary = {
        "error_quantiles": err.to_dict(orient="records"),
        "model_choice": probe_sum.iloc[0].to_dict(),
        "policy_decomposition": pol.to_dict(orient="records"),
        "replay_prediction_error": rep.to_dict(orient="records"),
        "note": "fixed-state probe compares model choices on identical logged states; actual_demand_original_action is not a counterfactual for the chosen action",
    }
    (OUT / "error_to_decision_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("\nERROR QUANTILES\n", err.round(3).to_string(index=False))
    print("\nMODEL CHOICE\n", probe_sum.round(4).to_string(index=False))
    print("\nPOLICY DECOMPOSITION\n", pol.round(2).to_string(index=False))
    print("\nREPLAY ERRORS\n", rep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
