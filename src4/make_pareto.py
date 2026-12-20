"""Post-freeze multi-objective view: Pareto frontier, per-model day-cluster CIs and
kernel ESS by discount bin.

Reads only frozen result files (no refitting, no test re-evaluation):
  experiments4/results/test_predictions.csv   per-row test predictions (all 5 models)
  experiments4/results/kernel_diag_{nw,ll}.csv per-row ESS / max weight
  experiments4/results/gam_summary.json       GAM effective degrees of freedom
  experiments4/results/frozen_config.json     selected hyper-parameters
  data/processed/bakery_pricing_log.csv       train split, only to count OLS columns

Writes NEW files only; nothing frozen is overwritten:
  experiments4/results/pareto_metrics.csv
  experiments4/results/pareto_frontier.csv
  experiments4/results/ess_by_discount.csv
  paper4/figures/fig_pareto.png

This is a post-hoc visualisation added after the frozen test evaluation; it does
not change any frozen number and does not participate in the verdict.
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
RES = ROOT / "experiments4" / "results"
FIG = ROOT / "paper4" / "figures"

SEED = 20261218
N_BOOT = 1000
MODELS = ["OLS", "NW", "LL", "GAM", "LightGBM"]
COLORS = {"OLS": "#7f7f7f", "NW": "#56B4E9", "LL": "#009E73",
          "GAM": "#0072B2", "LightGBM": "#D55E00"}

# Axis pairs reported in the paper: (name, x column, y column), all "lower is better".
AXES = [
    ("MAE + |bias_0.4|", "MAE", "abs_bias_a04"),
    ("MAE + RMSE", "MAE", "RMSE"),
    ("MAE + MAE_0.4", "MAE", "MAE_a04"),
    ("MAE + MAE_boundary", "MAE", "MAE_boundary"),
    ("MAE + MAE_interior", "MAE", "MAE_interior"),
]


def day_cluster_ci(df, values, mask, stat, n_boot=N_BOOT, seed=SEED):
    """Day-cluster bootstrap CI for a row-level statistic.

    ``stat`` maps a vector of row-level errors to the scalar of interest, so that
    nonlinear quantities such as |mean signed error| are bootstrapped correctly.
    """
    mask = np.asarray(mask, bool)
    dates = df.loc[mask, "date"].astype(str).to_numpy()
    vals = np.asarray(values, float)[mask]
    days = np.unique(dates)
    idx = {d: np.where(dates == d)[0] for d in days}
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for k in range(n_boot):
        draw = rng.choice(days, len(days), replace=True)
        reps[k] = stat(vals[np.concatenate([idx[d] for d in draw])])
    obs = stat(vals)
    return obs, float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))


def model_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    y = pred["demand_realized"].to_numpy(float)
    a = pred["discount_rate"].to_numpy(float)
    masks = {
        "all": np.ones(len(pred), bool),
        "a04": a == 0.4,
        "boundary": a <= 0.5,
        "interior": a >= 0.7,
    }
    rows = []
    for m in MODELS:
        p = pred[f"pred_{m}"].to_numpy(float)
        signed = p - y
        abserr = np.abs(signed)
        r = {"model": m, "RMSE": float(np.sqrt(np.mean(signed ** 2))),
             "n": int(len(pred)), "n_a04": int(masks["a04"].sum()),
             "n_boundary": int(masks["boundary"].sum())}
        for tag, mask in masks.items():
            mae, lo, hi = day_cluster_ci(pred, abserr, mask, np.mean)
            r[f"MAE{'' if tag == 'all' else '_' + tag}"] = mae
            if tag == "all":
                r["MAE_lo"], r["MAE_hi"] = lo, hi
        for tag in ("a04", "boundary"):
            b, lo, hi = day_cluster_ci(pred, signed, masks[tag], lambda v: abs(float(v.mean())))
            r[f"abs_bias_{tag}"] = b
            if tag == "a04":
                r["abs_bias_a04_lo"], r["abs_bias_a04_hi"] = lo, hi
            else:
                r["abs_bias_boundary_lo"], r["abs_bias_boundary_hi"] = lo, hi
        for tag in ("boundary", "interior"):
            mae, lo, hi = day_cluster_ci(pred, abserr, masks[tag], np.mean)
            r[f"MAE_{tag}_lo"], r[f"MAE_{tag}_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def complexity_table() -> dict:
    """Effective degrees of freedom analogue, with the basis recorded per model."""
    gam = json.loads((RES / "gam_summary.json").read_text(encoding="utf-8"))
    cfg = json.loads((RES / "frozen_config.json").read_text(encoding="utf-8"))
    log = pd.read_csv(ROOT / "data" / "processed" / "bakery_pricing_log.csv", encoding="utf-8-sig")
    tr = log[(log["action_valid"] == 1) & (log["split"] == "train")]
    cat = ["sku_id", "store_id", "slot_id", "is_weekend", "weather"]
    n_ols = 4 + sum(int(tr[c].astype(str).nunique()) for c in cat) + 1
    ess = {}
    for k in ("nw", "ll"):
        d = pd.read_csv(RES / f"kernel_diag_{k}.csv", encoding="utf-8-sig")
        ess[k.upper()] = float(d["ess"].mean())
    lgbm = cfg["selected"]["lgbm"]
    n_leaf_ub = int(lgbm["n_estimators"]) * int(lgbm["params"]["num_leaves"])
    return {
        "OLS": (n_ols, f"{n_ols} 个回归系数（4 数值 + 22 one-hot + 截距）"),
        "NW": (ess["NW"], "逐点有效样本量 ESS 的测试集均值"),
        "LL": (ess["LL"], "逐点有效样本量 ESS 的测试集均值"),
        "GAM": (float(gam["edf_total"]), "惩罚似然下的总有效自由度 EDF"),
        "LightGBM": (n_leaf_ub, f"{lgbm['n_estimators']} 棵树 × 每棵至多 "
                                f"{lgbm['params']['num_leaves']} 叶 = 上界"),
    }


def non_dominated(df: pd.DataFrame, cols) -> list[str]:
    out = []
    for i in df.index:
        dominated = False
        for j in df.index:
            if i == j:
                continue
            if (all(df.loc[j, c] <= df.loc[i, c] for c in cols)
                    and any(df.loc[j, c] < df.loc[i, c] for c in cols)):
                dominated = True
                break
        if not dominated:
            out.append(df.loc[i, "model"])
    return out


def ess_by_discount() -> pd.DataFrame:
    log = pd.read_csv(ROOT / "data" / "processed" / "bakery_pricing_log.csv", encoding="utf-8-sig")
    te = log[(log["action_valid"] == 1) & (log["split"] == "test")].reset_index(drop=True)
    out = None
    for k in ("nw", "ll"):
        d = pd.read_csv(RES / f"kernel_diag_{k}.csv", encoding="utf-8-sig")
        assert (d["date"].astype(str).to_numpy() == te["date"].astype(str).to_numpy()).all()
        d["discount_rate"] = te["discount_rate"].to_numpy()
        g = d.groupby("discount_rate").agg(
            n=("ess", "size"),
            ess_mean=("ess", "mean"),
            ess_min=("ess", "min"),
            ess_lt10=("ess", lambda s: int((s < 10).sum())),
            wmax_mean=("wmax", "mean"),
        ).round(3)
        g.columns = [f"{k.upper()}_{c}" for c in g.columns]
        out = g if out is None else out.join(g.drop(columns=[f"{k.upper()}_n"]))
    out = out.reset_index()
    out["NW_n"] = out["NW_n"].astype(int)
    return out.rename(columns={"NW_n": "n"})


def bubble_size(c: float) -> float:
    lo, hi = np.log10(20.0), np.log10(7000.0)
    return 70.0 + 300.0 * (np.log10(c) - lo) / (hi - lo)


def fmt_complexity(c: float) -> str:
    """Integers stay integral (OLS 27, LightGBM 6231); the rest keep one decimal so
    the bubble labels read exactly like the numbers quoted in the paper text
    (GAM 31.7, NW 132.6, LL 155.5)."""
    return f"{c:.0f}" if float(c).is_integer() else f"{c:.1f}"


def panel(ax, df, xcol, ycol, xlo, xhi, ylo, yhi, title, xlabel, ylabel,
          frontier, offsets, note=None):
    for _, r in df.iterrows():
        ax.errorbar(r[xcol], r[ycol],
                    xerr=[[r[xcol] - r[xlo]], [r[xhi] - r[xcol]]],
                    yerr=[[r[ycol] - r[ylo]], [r[yhi] - r[ycol]]],
                    fmt="none", ecolor=COLORS[r["model"]], elinewidth=0.9,
                    alpha=0.55, capsize=2.5, zorder=1)
        ax.scatter(r[xcol], r[ycol], s=bubble_size(r["complexity"]),
                   color=COLORS[r["model"]], alpha=0.55, linewidths=0.8,
                   edgecolors="white", zorder=2)
        ax.annotate(f"{r['model']}\n({fmt_complexity(r['complexity'])})",
                    (r[xcol], r[ycol]), textcoords="offset points",
                    xytext=offsets[r["model"]], ha="center", fontsize=7.2,
                    color="0.2", zorder=3)
    f = df[df["model"].isin(frontier)].sort_values(xcol)
    if len(f) > 1:
        ax.plot(f[xcol], f[ycol], color="0.35", lw=1.1, ls="--", zorder=1)
        ax.annotate("frontier", (f[xcol].mean(), f[ycol].mean()),
                    textcoords="offset points", xytext=(6, 0), ha="left",
                    fontsize=7, color="0.35", rotation=90, va="center")
    if note:
        ax.annotate(note["text"], xy=note["xy"], xytext=note["xytext"],
                    fontsize=7.2, color="0.25", ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="0.92", lw=0.6)
    ax.set_axisbelow(True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(RES / "test_predictions.csv", encoding="utf-8-sig")
    met = model_metrics(pred)
    comp = complexity_table()
    met["complexity"] = met["model"].map(lambda m: comp[m][0])
    met["complexity_basis"] = met["model"].map(lambda m: comp[m][1])
    met = met.sort_values("MAE").reset_index(drop=True)
    met.to_csv(RES / "pareto_metrics.csv", index=False, encoding="utf-8-sig")

    frows = []
    for name, xc, yc in AXES:
        nd = non_dominated(met, [xc, yc])
        frows.append({"axes": name, "x": xc, "y": yc, "non_dominated": "|".join(nd),
                      "gam_on_frontier": "GAM" in nd})
    fdf = pd.DataFrame(frows)
    fdf.to_csv(RES / "pareto_frontier.csv", index=False, encoding="utf-8-sig")

    ess = ess_by_discount()
    ess.to_csv(RES / "ess_by_discount.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=300, constrained_layout=True)
    off_a = {"OLS": (0, 14), "NW": (0, 14), "LL": (0, -28),
             "GAM": (0, -30), "LightGBM": (0, 14)}
    off_b = {"OLS": (0, 14), "NW": (0, -28), "LL": (0, 14),
             "GAM": (0, 16), "LightGBM": (0, -30)}
    panel(axes[0], met, "MAE", "abs_bias_a04", "MAE_lo", "MAE_hi",
          "abs_bias_a04_lo", "abs_bias_a04_hi",
          "(a) Overall MAE vs |bias| at 0.4 discount",
          "Test MAE, all rows (units/slot)", "|Bias| at 0.4 discount (units)",
          fdf.loc[0, "non_dominated"].split("|"), off_a)
    panel(axes[1], met, "MAE", "MAE_boundary", "MAE_lo", "MAE_hi",
          "MAE_boundary_lo", "MAE_boundary_hi",
          "(b) Overall MAE vs boundary MAE (<=0.5)",
          "Test MAE, all rows (units/slot)", "Test MAE, boundary rows (units)",
          fdf.loc[3, "non_dominated"].split("|"), off_b,
          note={"text": "LightGBM is better on both axes\n(GAM dominated here)",
                "xy": (2.283, 5.752), "xytext": (2.40, 5.25)})
    for a in axes:
        a.set_xlim(2.08, 2.78)
    fig.savefig(FIG / "fig_pareto.png", bbox_inches="tight")
    plt.close(fig)

    print(met[["model", "MAE", "MAE_lo", "MAE_hi", "abs_bias_a04",
               "abs_bias_a04_lo", "abs_bias_a04_hi", "MAE_boundary",
               "complexity", "complexity_basis"]].round(4).to_string(index=False))
    print()
    print(fdf.to_string(index=False))
    print()
    print(ess.to_string(index=False))


if __name__ == "__main__":
    main()
