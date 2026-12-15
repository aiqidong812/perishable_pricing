"""Create paper figures from frozen stage-4 result files (no refitting).

Figures 1--3 read `experiments3/results/`; Figure 4 reads the post-hoc
multi-seed / fixed-bandwidth outputs under `experiments3/results/multiseed/`.
Nothing is refitted here.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments3" / "results"
FIG = ROOT / "paper3" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300,
})

# Figure 1: validation selection
sel = pd.read_csv(RES / "selection.csv", encoding="utf-8-sig")
ll = sel[sel.model == "LL"].sort_values("h")
nw = sel[sel.model == "NW"].iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55))
for ax, col, title in [(axes[0], "boundary", "(a) Boundary MAE (a<=0.5)"),
                       (axes[1], "overall", "(b) Overall MAE")]:
    ax.plot(ll.h, ll[col], "o-", color="#1f4e79", lw=1.6, ms=5, label="LL (validation)")
    ax.axhline(nw[col], color="#b03a2e", ls="--", lw=1.2, label="NW h=0.6")
    ax.axvline(1.2, color="#7f8c8d", ls=":", lw=1.0)
    ax.set_xlabel("Bandwidth h")
    ax.set_ylabel("MAE (units/slot)")
    ax.set_title(title)
    ax.set_xticks([0.8, 1.0, 1.2, 1.5])
    ax.grid(axis="y", alpha=0.25)
axes[0].annotate("selected h=1.2", xy=(1.2, ll.boundary.min()), xytext=(1.23, ll.boundary.min() + 0.06),
                 fontsize=7, color="#555555")
h, lab = axes[0].get_legend_handles_labels()
axes[1].legend(h, lab, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.tight_layout()
fig.savefig(FIG / "fig3_selection.png", bbox_inches="tight")
plt.close(fig)

# Figure 2: test MAE by discount bin
d = pd.read_csv(RES / "test_predictions.csv", encoding="utf-8-sig")
d["e_nw"] = (d.pred_nw - d.demand_realized).abs()
d["e_ll"] = (d.pred_ll - d.demand_realized).abs()
rows = []
for a, g in d.groupby("discount_rate"):
    rows.append({"discount_rate": a, "n": len(g), "NW": g.e_nw.mean(), "LL": g.e_ll.mean()})
bins = pd.DataFrame(rows).sort_values("discount_rate")
bins.to_csv(FIG / "fig_bin_metrics.csv", index=False, encoding="utf-8-sig")
x = np.arange(len(bins)); w = 0.38
fig, ax = plt.subplots(figsize=(6.9, 2.7))
ax.bar(x - w / 2, bins.NW, w, label="NW h=0.6", color="#b03a2e")
ax.bar(x + w / 2, bins.LL, w, label="LL h=1.2", color="#1f4e79")
for i, r in bins.iterrows():
    ax.text(i, max(r.NW, r.LL) + 0.25, f"n={int(r.n)}", ha="center", fontsize=7, color="#555555")
ax.set_xticks(x); ax.set_xticklabels([f"{a:.1f}" for a in bins.discount_rate])
ax.set_xlabel("Discount rate a"); ax.set_ylabel("Test MAE (units/slot)")
ax.set_title("Test error by discount bin")
ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig3_bins.png", bbox_inches="tight")
plt.close(fig)

# Figure 3: pooled day-cluster bootstrap distributions
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.55))
for ax, subset, title in [(axes[0], "a04", "(a) a=0.4 (33 rows, 20 days)"),
                          (axes[1], "boundary", "(b) a<=0.5 (116 rows, 30 days)")]:
    rep = pd.read_csv(RES / f"bootstrap_{subset}_replicates.csv", encoding="utf-8-sig")
    js = json.loads((RES / f"bootstrap_{subset}.json").read_text(encoding="utf-8"))
    ax.hist(rep.delta, bins=45, density=True, color="#5b8db8", alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#b03a2e", lw=1.2, ls="--")
    ax.axvline(js["observed"]["delta"], color="black", lw=1.2)
    ax.axvline(js["ci95"][0], color="#555555", lw=0.9, ls=":")
    ax.axvline(js["ci95"][1], color="#555555", lw=0.9, ls=":")
    ax.set_title(title); ax.set_xlabel("Delta MAE (LL - NW)"); ax.set_ylabel("Density")
    ax.text(0.02, 0.95, f"p={js['p_one_sided']:.3f}", transform=ax.transAxes, va="top", fontsize=8)
axes[0].legend([], frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig3_bootstrap.png", bbox_inches="tight")
plt.close(fig)

# Figure 4: post-hoc multi-seed check -- pooled effect by bandwidth (a) and
# per-seed 4-fold relative improvement under selected vs fixed bandwidth (b)
MS = RES / "multiseed"
FH = MS / "fixed_h"
pooled = pd.read_csv(FH / "pooled_by_h.csv", encoding="utf-8-sig")
fixed = pd.read_csv(FH / "summary_fixed_h.csv", encoding="utf-8-sig")
selh = pd.read_csv(MS / "summary.csv", encoding="utf-8-sig")
m = fixed[["seed", "rel_reduction"]].merge(
    selh[["seed", "h_ll", "rel_reduction"]], on="seed", suffixes=("_fixed", "_sel"))

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.85), gridspec_kw={"width_ratios": [1.0, 1.25]})
ax = axes[0]
labels = {"h0.8": "0.8", "h1.0": "1.0", "h1.2": "1.2", "h1.5": "1.5", "havg": "h-avg"}
y = np.arange(len(pooled))[::-1]
ax.errorbar(pooled.delta, y, xerr=[pooled.delta - pooled.ci95_lo, pooled.ci95_hi - pooled.delta],
            fmt="o", color="#1f4e79", ecolor="#1f4e79", elinewidth=1.4, capsize=3, ms=5)
ax.axvline(0, color="#b03a2e", ls="--", lw=1.1)
thr = -0.08 * float(pooled.mae_nw.iloc[0])
ax.axvline(thr, color="#7f8c8d", ls=":", lw=1.1)
ax.text(thr, y.max() + 0.55, "8% improvement\n(Delta=-0.810)", ha="center", va="bottom",
        fontsize=6.5, color="#555555")
ax.set_yticks(y)
ax.set_yticklabels([labels[k] for k in pooled.h])
ax.set_ylim(y.min() - 0.6, y.max() + 1.55)
ax.set_xlabel("Delta MAE (LL - NW), units/slot")
ax.set_ylabel("Fixed bandwidth h")
ax.set_title("(a) Pooled 10 seeds (268 rows, 183 clusters)", fontsize=9)
ax.grid(axis="x", alpha=0.25)

ax = axes[1]
xs = np.arange(len(m))
ax.plot(xs, m.rel_reduction_sel * 100, "o", mfc="white", mec="#7f8c8d", ms=5,
        label="selected h (validation)")
ax.plot(xs, m.rel_reduction_fixed * 100, "o", color="#1f4e79", ms=5,
        label="fixed h=1.2")
for xi, a, b in zip(xs, m.rel_reduction_sel * 100, m.rel_reduction_fixed * 100):
    ax.plot([xi, xi], [a, b], color="#bbbbbb", lw=1.0, zorder=0)
ax.axhline(0, color="#b03a2e", ls="--", lw=1.1)
ax.axhline(8, color="#7f8c8d", ls=":", lw=1.1)
ax.text(len(m) - 0.5, 9.2, "8% threshold", ha="right", va="bottom", fontsize=6.5, color="#555555")
lo, hi = ax.get_ylim()
ax.set_ylim(min(lo, -36), 22)
ax.set_xticks(xs)
ax.set_xticklabels([str(s)[-4:] for s in m.seed], rotation=60, fontsize=6.5)
ax.set_xlabel("Seed (last four digits of 202506xx)")
ax.set_ylabel("4-fold relative improvement (%)")
ax.set_title("(b) Per-seed 4-fold relative improvement", fontsize=9)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, fontsize=6.5, loc="upper left", handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout()
fig.savefig(FIG / "fig3_multiseed.png", bbox_inches="tight")
plt.close(fig)
print("wrote", [str(p) for p in sorted(FIG.glob("fig3_*.png"))])
