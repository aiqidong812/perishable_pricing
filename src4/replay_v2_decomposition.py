"""Derive the 50-seed quantity / realized-unit-revenue decomposition from replay_v2 outputs.

Reads existing replay_v2_multiseed.csv only; does not refit models or rerun the replay.
Writes replay_v2_decomposition.csv (target - base, per-seed symmetric decomposition).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments4" / "results" / "replay_v2" / "replay_v2_multiseed.csv"
OUT = ROOT / "experiments4" / "results" / "replay_v2" / "replay_v2_decomposition.csv"

PAIRS = [
    ("myopic_gam", "guardrail_gam", "GAM: add evening guardrail"),
    ("guardrail_lgbm", "guardrail_gam", "guardrail: GAM vs LightGBM"),
    ("guardrail_gam", "tiered_rule", "tiered_rule vs guardrail GAM"),
    ("status_quo", "guardrail_gam", "guardrail GAM vs status_quo"),
    ("status_quo", "tiered_rule", "tiered_rule vs status_quo"),
]


def main() -> None:
    df = pd.read_csv(SRC)
    rows = []
    for base, target, label in PAIRS:
        b = df[df["policy"] == base].set_index("seed")
        t = df[df["policy"] == target].set_index("seed")
        q0, q1 = b["sold_units"], t["sold_units"]
        p0, p1 = b["revenue"] / q0, t["revenue"] / q1
        qe = (q1 - q0) * (p0 + p1) / 2
        pe = (p1 - p0) * (q0 + q1) / 2
        net = t["profit"] - b["profit"]
        rows.append(
            {
                "base": base,
                "target": target,
                "label": label,
                "n_seeds": len(b),
                "profit_diff_mean": net.mean(),
                "quantity_effect_mean": qe.mean(),
                "price_mix_effect_mean": pe.mean(),
                "decomp_residual_mean": (net - qe - pe).mean(),
                "base_sold_mean": q0.mean(),
                "target_sold_mean": q1.mean(),
                "base_realized_price_mean": p0.mean(),
                "target_realized_price_mean": p1.mean(),
                "base_waste_rate_mean": b["waste_rate"].mean(),
                "target_waste_rate_mean": t["waste_rate"].mean(),
                "base_lost_units_mean": b["lost_units"].mean(),
                "target_lost_units_mean": t["lost_units"].mean(),
                "base_mean_discount_mean": b["mean_discount"].mean(),
                "target_mean_discount_mean": t["mean_discount"].mean(),
            }
        )
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(rows)} comparisons)")


if __name__ == "__main__":
    main()
