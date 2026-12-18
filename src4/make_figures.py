"""Create the two A4 figures from frozen result tables (no refitting)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments4" / "results"
FIG = ROOT / "paper4" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = ["OLS", "NW", "LL", "GAM", "LightGBM"]
COLORS = {"OLS": "#7f7f7f", "NW": "#56B4E9", "LL": "#009E73",
          "GAM": "#0072B2", "LightGBM": "#D55E00"}
MARKERS = {"OLS": "o", "NW": "v", "LL": "^", "GAM": "o", "LightGBM": "s"}


def smooth(pe, var, ref):
    x = pe[pe.variable == var].sort_values("value").copy()
    base = float(x.loc[(x.value - float(ref)).abs().idxmin(), "effect"])
    x["rel"] = x.effect / base
    x["lo_rel"] = x.lo / base
    x["hi_rel"] = x.hi / base
    return x


def factor(pe, var, ref_level):
    x = pe[pe.variable == var].copy()
    base = float(x.loc[x.level.astype(str) == str(ref_level), "effect"].iloc[0])
    x["rel"] = x.effect / base
    x["lo_rel"] = x.lo / base
    x["hi_rel"] = x.hi / base
    return x


def main():
    pe = pd.read_csv(RES / "partial_effects.csv", encoding="utf-8-sig")
    bd = pd.read_csv(RES / "test_by_discount.csv", encoding="utf-8-sig")
    metrics = pd.read_csv(RES / "test_metrics.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.9), dpi=300, constrained_layout=True)
    ax = axes.ravel()

    d = smooth(pe, "discount_rate", 1.0)
    ax[0].fill_between(d.value, d.lo_rel, d.hi_rel, color="#9ecae1", alpha=0.55, linewidth=0)
    ax[0].plot(d.value, d.rel, color="#08519c", marker="o", ms=3.2, lw=1.4)
    ax[0].axhline(1, color="0.4", lw=0.8, ls=":")
    ax[0].set_xlabel("Discount rate")
    ax[0].set_ylabel("Demand factor\n(full price = 1)")
    ax[0].set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax[0].annotate("train n(0.4)=125", xy=(0.405, 3.6), fontsize=7, color="0.3")
    ax[0].set_title("(a) Discount", loc="left", fontsize=9)

    for j, (var, ref, xlabel, title) in enumerate([
        ("inventory_start", "median", "Inventory at slot start (units)", "(b) Inventory"),
        ("shelf_life_remaining_h", "median", "Remaining shelf life (hours)", "(c) Shelf life"),
        ("demand_forecast", "median", "Pre-decision forecast (units)", "(d) Forecast"),
    ], start=1):
        refv = float(pe[pe.variable == var].value.median()) if ref == "median" else float(ref)
        x = smooth(pe, var, refv)
        ax[j].fill_between(x.value, x.lo_rel, x.hi_rel, color="#9ecae1", alpha=0.55, linewidth=0)
        ax[j].plot(x.value, x.rel, color="#08519c", lw=1.4)
        ax[j].axhline(1, color="0.4", lw=0.8, ls=":")
        ax[j].set_xlabel(xlabel)
        ax[j].set_ylabel("Demand factor\n(median = 1)")
        ax[j].set_title(title, loc="left", fontsize=9)

    slot = factor(pe, "slot_id", "1")
    ax[4].errorbar(slot.level.astype(int), slot.rel, yerr=[slot.rel - slot.lo_rel, slot.hi_rel - slot.rel],
                   fmt="o-", color="#08519c", ms=3.5, lw=1.2, capsize=2)
    ax[4].axhline(1, color="0.4", lw=0.8, ls=":")
    ax[4].set_xticks(range(1, 8))
    ax[4].set_xlabel("Time slot")
    ax[4].set_ylabel("Demand factor\n(slot 1 = 1)")
    ax[4].set_title("(e) Time slot", loc="left", fontsize=9)

    sku = factor(pe, "sku_id", "BGL")
    ax[5].errorbar(np.arange(len(sku)), sku.rel, yerr=[sku.rel - sku.lo_rel, sku.hi_rel - sku.rel],
                   fmt="o", color="#08519c", ms=3.5, capsize=2)
    ax[5].axhline(1, color="0.4", lw=0.8, ls=":")
    ax[5].set_xticks(np.arange(len(sku)))
    ax[5].set_xticklabels(sku.level, rotation=45, ha="right", fontsize=7)
    ax[5].set_ylabel("Demand factor\n(BGL = 1)")
    ax[5].set_title("(f) SKU", loc="left", fontsize=9)

    for a in ax:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(axis="y", color="0.92", lw=0.6)
    fig.savefig(FIG / "fig_gam_effects.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), dpi=300, constrained_layout=True)
    rates = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    x = np.arange(len(rates))
    for model in MODEL_ORDER:
        s = bd[bd.model == model].set_index("discount_rate").loc[rates]
        axes[0].plot(x, s.MAE, marker=MARKERS[model], color=COLORS[model], lw=1.4,
                     ms=3.6, label=model)
        axes[1].plot(x, s.Bias, marker=MARKERS[model], color=COLORS[model], lw=1.4,
                     ms=3.6, label=model)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels([f"{r:.1f}" for r in rates])
        a.set_xlabel("Discount rate")
        a.axvspan(5.55, 6.45, color="0.92", zorder=0)
        a.axhline(0, color="0.4", lw=0.8)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(axis="y", color="0.92", lw=0.6)
    axes[0].set_ylabel("Test MAE (units)")
    axes[1].set_ylabel("Test bias (pred - actual)")
    axes[0].set_title("(a) Error by discount bin", loc="left", fontsize=9)
    axes[1].set_title("(b) Bias by discount bin", loc="left", fontsize=9)
    axes[1].annotate("4-fold", xy=(6, axes[1].get_ylim()[1] * 0.9), ha="center",
                     fontsize=7, color="0.35")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.savefig(FIG / "fig_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    print("wrote", FIG / "fig_gam_effects.png", FIG / "fig_model_comparison.png")
    print(metrics[["model", "MAE", "Bias", "MAE_a04"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
