"""Plot the frozen OPE validation tables; no statistics are recomputed."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments3/results/ope_validation"
FIG = OUT

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300,
})
COLORS = {
    "behavior": "#6B7280",
    "fixed_09": "#4C78A8",
    "time_rule": "#F2A541",
    "dynamic": "#2A9D8F",
}
LABELS = {
    "behavior": "behavior",
    "fixed_09": "fixed 0.9",
    "time_rule": "time rule",
    "dynamic": "dynamic",
}
ORDER = ["behavior", "fixed_09", "time_rule", "dynamic"]
METHODS = ["IPS", "SNIPS", "DM", "KernelDM", "DR"]
METHOD_COLORS = {
    "IPS": "#B03A2E", "SNIPS": "#E76F51", "DM": "#264653",
    "KernelDM": "#2A9D8F", "DR": "#7B2CBF",
}
METHOD_MARKERS = {"IPS": "o", "SNIPS": "s", "DM": "^", "KernelDM": "D", "DR": "v"}


def main() -> None:
    val = pd.read_csv(OUT / "phase2_policy_values_b_conditional.csv")
    est = pd.read_csv(OUT / "ope_estimates.csv")
    diag = json.loads((OUT / "ope_diagnostics.json").read_text(encoding="utf-8"))
    val = val.set_index("policy").loc[ORDER].reset_index()
    est = est.set_index("policy").loc[ORDER].reset_index()

    # Figure 1: true 30-day value with 95% CI.
    fig, ax = plt.subplots(figsize=(6.6, 2.55))
    x = np.arange(len(ORDER))
    for i, r in val.iterrows():
        ax.errorbar(
            x[i], r["mean_profit"],
            yerr=[[r["mean_profit"] - r["ci_low"]], [r["ci_high"] - r["mean_profit"]]],
            fmt="o", ms=6, color=COLORS[r["policy"]], ecolor=COLORS[r["policy"]],
            elinewidth=1.4, capsize=4,
        )
        ax.annotate(f"{r['mean_profit']/1000:.1f}k", (x[i], r["mean_profit"]),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([LABELS[p] for p in ORDER])
    ax.set_ylabel("30-day profit (CNY)")
    ax.set_title("Simulator policy value (B-conditional, 200 seeds)")
    ax.set_ylim(67500, 72500)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(FIG / "fig_policy_values.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: OPE estimates vs simulator truth (log y).
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    group_x = np.arange(len(ORDER))
    offsets = np.linspace(-0.21, 0.21, len(METHODS))
    truth = est["true_value"].to_numpy()
    ax.scatter(group_x, truth, marker="*", s=150, color="black", zorder=5, label="simulator truth")
    for j, m in enumerate(METHODS):
        key = {"IPS": "ips", "SNIPS": "snips", "DM": "dm", "KernelDM": "kernel_dm", "DR": "dr"}[m]
        vals = est[key].to_numpy(dtype=float)
        ax.scatter(group_x + offsets[j], vals, marker=METHOD_MARKERS[m], s=30,
                   color=METHOD_COLORS[m], label=m, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(3e3, 1.3e5)
    ax.set_xticks(group_x); ax.set_xticklabels([LABELS[p] for p in ORDER])
    ax.set_ylabel("30-day value estimate (CNY, log scale)")
    ax.set_title("OPE estimates against simulator truth")
    ax.grid(axis="y", which="both", alpha=0.20)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(FIG / "fig_ope_estimates.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: support diagnostics.
    sup = diag["support"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    ess = np.array([sup[p]["ess_frac"] for p in ORDER])
    for i, v in enumerate(ess):
        axes[0].scatter(i, v, s=55, color=COLORS[ORDER[i]], zorder=3)
        axes[0].text(i, v * 1.35, f"{v:.3f}", ha="center", fontsize=7)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-3, 1.6)
    axes[0].axhline(0.1, color="#B03A2E", ls="--", lw=1.0)
    axes[0].text(3.35, 0.115, "10%", color="#B03A2E", ha="right", fontsize=7)
    axes[0].set_xticks(group_x); axes[0].set_xticklabels([LABELS[p] for p in ORDER], rotation=15)
    axes[0].set_ylabel("ESS / episodes (log scale)")
    axes[0].set_title("(a) Effective sample size")

    match = np.array([sup[p]["rule_match_share"] for p in ORDER])
    axes[1].bar(group_x, match, color=[COLORS[p] for p in ORDER], width=0.62)
    axes[1].set_ylim(0, 1.0)
    axes[1].axhline(0.5, color="#B03A2E", ls="--", lw=1.0)
    for i, v in enumerate(match):
        axes[1].text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=7)
    axes[1].set_xticks(group_x); axes[1].set_xticklabels([LABELS[p] for p in ORDER], rotation=15)
    axes[1].set_ylabel("share of logged actions")
    axes[1].set_title("(b) Target rule matches logged action")
    fig.tight_layout()
    fig.savefig(FIG / "fig_support.png", bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame({
        "policy": ORDER,
        "true_value": truth,
        "ips": est["ips"], "snips": est["snips"], "dm": est["dm"],
        "kernel_dm": est["kernel_dm"], "dr": est["dr"],
        "ess_frac": ess, "rule_match_share": match,
    }).to_csv(OUT / "figure_metrics.csv", index=False, encoding="utf-8-sig")
    print("wrote", [str(p) for p in sorted(FIG.glob("fig_*.png"))])


if __name__ == "__main__":
    main()
