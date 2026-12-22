"""Post-freeze multi-objective view: generalisation vs readability.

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
  experiments4/results/interpretability_scorecard.csv
  paper4/figures/fig_pareto.png

This is a post-hoc visualisation added after the frozen test evaluation; it does
not change any frozen number and does not participate in the verdict.

The four readability criteria in ``CRITERIA`` / ``SCORECARD`` are defined by this
paper, not taken from a validated interpretability scale. They are judged on the
model form (what the fitted model exposes by itself), and every cell records the
file or field that supports it, so each entry can be checked by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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

# Readability criteria (self-defined, judged on the model form).
CRITERIA = [
    ("C1", "C1 native per-variable effect",
     "模型本身给出每个变量的效应（系数或平滑曲线），不依赖事后解释工具"),
    ("C2", "C2 interval for each effect",
     "每个变量效应附带区间（标准误或 95% 逐点带）"),
    ("C3", "C3 per-variable decomposition",
     "单个预测可按变量拆成可读成分之和"),
    ("C4", "C4 no interaction between effects",
     "拟合函数中变量的最高交互阶数为 1"),
]

SCORECARD = {
    "OLS": {
        "C1": (True, "27 个系数（4 数值 + 22 one-hot + 截距），可按变量归组；本次未单独导出系数表"),
        "C2": (True, "最小二乘标准误可直接给出系数区间（本次未导出）"),
        "C3": (True, "预测等于 27 项线性加和"),
        "C4": (True, "设计矩阵不含交互项"),
    },
    "NW": {
        "C1": (False, "模型只输出预测值；kernel_diag_nw.csv 仅记录逐点 ESS 与最大权重"),
        "C2": (False, "没有逐变量效应，也就没有效应区间"),
        "C3": (False, "一个预测是约 133 个邻居的加权平均（kernel_diag_nw.csv 的 ESS 均值），成分是邻居而非变量"),
        "C4": (False, "核权重在 9 个变量上联合计算距离，交互阶数不受限"),
    },
    "LL": {
        "C1": (False, "模型只输出预测值；kernel_diag_ll.csv 仅记录逐点 ESS 与最大权重"),
        "C2": (False, "没有逐变量效应，也就没有效应区间"),
        "C3": (False, "一个预测是约 155 个邻居的加权平均（kernel_diag_ll.csv 的 ESS 均值），成分是邻居而非变量"),
        "C4": (False, "核权重在 9 个变量上联合计算距离，交互阶数不受限"),
    },
    "GAM": {
        "C1": (True, "partial_effects.csv 给出 4 条平滑曲线与 5 组因子水平"),
        "C2": (True, "partial_effects.csv 的 lo/hi（95% 逐点带，比值带口径见论文 2.3 节）"),
        "C3": (True, "预测是 9 个项的贡献之和（gam_summary.json 的 10 个 term 含截距）"),
        "C4": (True, "gam_summary.json 记录 interaction=false"),
    },
    "LightGBM": {
        "C1": (False, "201 棵树、每棵至多 31 叶；本次结果未导出特征重要性或 SHAP"),
        "C2": (False, "没有逐变量效应区间"),
        "C3": (False, "一个预测是 201 棵树路径之和"),
        "C4": (False, "树模型允许高阶交互（num_leaves=31）"),
    },
}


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


def scorecard_frame() -> pd.DataFrame:
    """Long-format readability scorecard: one row per (criterion, model)."""
    rows = []
    for cid, name_en, meaning in CRITERIA:
        for m in MODELS:
            ok, evidence = SCORECARD[m][cid]
            rows.append({"criterion": cid, "criterion_en": name_en,
                         "meaning": meaning, "model": m,
                         "satisfied": int(ok), "evidence": evidence})
    df = pd.DataFrame(rows)
    score = df.groupby("model")["satisfied"].sum()
    df["model_score"] = df["model"].map(score)
    df["score_max"] = len(CRITERIA)
    return df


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
    return 60.0 + 260.0 * (np.log10(c) - lo) / (hi - lo)


def fmt_complexity(c: float) -> str:
    """Integers stay integral (OLS 27, LightGBM 6231); the rest keep one decimal so
    the bubble labels read exactly like the numbers quoted in the paper text
    (GAM 31.7, NW 132.6, LL 155.5)."""
    return f"{c:.0f}" if float(c).is_integer() else f"{c:.1f}"


def panel(ax, df, xcol, ycol, xlo, xhi, ylo, yhi, title, xlabel, ylabel,
          frontier, offsets, note=None, show_yerr=True):
    for _, r in df.iterrows():
        kw = dict(fmt="none", ecolor=COLORS[r["model"]], elinewidth=0.9,
                  alpha=0.55, capsize=2.2, zorder=1)
        xerr = [[r[xcol] - r[xlo]], [r[xhi] - r[xcol]]]
        if show_yerr:
            yerr = [[r[ycol] - r[ylo]], [r[yhi] - r[ycol]]]
            ax.errorbar(r[xcol], r[ycol], xerr=xerr, yerr=yerr, **kw)
        else:
            ax.errorbar(r[xcol], r[ycol], xerr=xerr, **kw)
        ax.scatter(r[xcol], r[ycol], s=bubble_size(r["complexity"]),
                   color=COLORS[r["model"]], alpha=0.55, linewidths=0.8,
                   edgecolors="white", zorder=2)
        ax.annotate(f"{r['model']}\n({fmt_complexity(r['complexity'])})",
                    (r[xcol], r[ycol]), textcoords="offset points",
                    xytext=offsets[r["model"]], ha="center", fontsize=6.8,
                    color="0.2", zorder=3)
    f = df[df["model"].isin(frontier)].sort_values(xcol)
    if len(f) > 1:
        ax.plot(f[xcol], f[ycol], color="0.35", lw=1.0, ls="--", zorder=1)
        ax.annotate("frontier", (f[xcol].mean(), f[ycol].mean()),
                    textcoords="offset points", xytext=(-5, 0), ha="right",
                    fontsize=6.5, color="0.35", rotation=90, va="center")
    if note:
        ax.annotate(note["text"], xy=note["xy"], xytext=note["xytext"],
                    fontsize=6.8, color="0.25", ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="0.92", lw=0.6)
    ax.set_axisbelow(True)


def scorecard_panel(ax, sc: pd.DataFrame):
    """Matrix of criteria (rows) by model (columns); filled cell = criterion met."""
    crits = [c[1] for c in CRITERIA]
    models = MODELS
    lookup = {(r.criterion, r.model): r.satisfied for r in sc.itertuples()}
    for i, (cid, _, _) in enumerate(CRITERIA):
        for j, m in enumerate(models):
            ok = bool(lookup[(cid, m)])
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   facecolor=COLORS[m] if ok else "0.94",
                                   edgecolor="white", lw=1.2, alpha=1.0 if ok else 1.0))
            ax.text(j, i, "✓" if ok else "—", ha="center", va="center",
                    fontsize=8.5, color="white" if ok else "0.55")
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(len(crits) - 0.5, -0.5)
    ax.set_xticks(range(len(models)))
    score = sc.groupby("model")["satisfied"].sum()
    ax.set_xticklabels([f"{m}\n{int(score[m])}/{len(CRITERIA)}" for m in models],
                       fontsize=7.2)
    ax.set_yticks(range(len(crits)))
    ax.set_yticklabels(crits, fontsize=7.2)
    ax.set_title("(c) Readability scorecard (filled = criterion met)",
                 loc="left", fontsize=8.2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Model (score = criteria met out of 4)", fontsize=7.8)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.8,
                         "xtick.labelsize": 7.2, "ytick.labelsize": 7.2})
    pred = pd.read_csv(RES / "test_predictions.csv", encoding="utf-8-sig")
    met = model_metrics(pred)
    comp = complexity_table()
    met["complexity"] = met["model"].map(lambda m: comp[m][0])
    met["complexity_basis"] = met["model"].map(lambda m: comp[m][1])
    sc = scorecard_frame()
    met["readability_score"] = met["model"].map(sc.groupby("model")["satisfied"].sum())
    met = met.sort_values("MAE").reset_index(drop=True)
    met.to_csv(RES / "pareto_metrics.csv", index=False, encoding="utf-8-sig")
    sc.to_csv(RES / "interpretability_scorecard.csv", index=False, encoding="utf-8-sig")

    frows = []
    for name, xc, yc in AXES:
        nd = non_dominated(met, [xc, yc])
        frows.append({"axes": name, "x": xc, "y": yc, "non_dominated": "|".join(nd),
                      "gam_on_frontier": "GAM" in nd})
    fdf = pd.DataFrame(frows)
    fdf.to_csv(RES / "pareto_frontier.csv", index=False, encoding="utf-8-sig")

    ess = ess_by_discount()
    ess.to_csv(RES / "ess_by_discount.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplot_mosaic(
        [["a", "b"], ["c", "c"]], figsize=(6.5, 6.4), dpi=300, layout="constrained",
        gridspec_kw={"height_ratios": [1.35, 1.0]})
    try:
        fig.get_layout_engine().set(wspace=0.06, hspace=0.10)
    except Exception:
        pass
    off_a = {"OLS": (0, 13), "NW": (0, 13), "LL": (0, -27),
             "GAM": (0, -29), "LightGBM": (0, 13)}
    off_b = {"OLS": (0, -25), "NW": (0, 14), "LL": (0, -26),
             "GAM": (0, -25), "LightGBM": (0, 14)}
    panel(ax["a"], met, "MAE", "abs_bias_a04", "MAE_lo", "MAE_hi",
          "abs_bias_a04_lo", "abs_bias_a04_hi",
          "(a) Generalisation: MAE vs |bias| at 0.4",
          "Test MAE, all rows (units/slot)", "|Bias| at 0.4 discount (units)",
          fdf.loc[0, "non_dominated"].split("|"), off_a)
    panel(ax["b"], met, "MAE", "readability_score", "MAE_lo", "MAE_hi",
          "readability_score", "readability_score",
          "(b) Generalisation vs readability score",
          "Test MAE, all rows (units/slot)", "Readability score (0-4)",
          [], off_b, show_yerr=False)
    # Padding below zero is only room for the two labels that sit under their
    # points; the tick labels stop at zero so no negative value is ever shown.
    ax["a"].set_ylim(-1.9, 16.8)
    ax["a"].set_yticks([0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0])
    ax["b"].set_ylim(-1.3, 4.6)
    ax["b"].set_yticks([0, 1, 2, 3, 4])
    for a in (ax["a"], ax["b"]):
        a.set_xlim(2.08, 2.78)
    scorecard_panel(ax["c"], sc)
    fig.savefig(FIG / "fig_pareto.png", bbox_inches="tight")
    plt.close(fig)

    print(met[["model", "MAE", "MAE_lo", "MAE_hi", "abs_bias_a04",
               "abs_bias_a04_lo", "abs_bias_a04_hi", "MAE_boundary",
               "complexity", "readability_score", "complexity_basis"]]
          .round(4).to_string(index=False))
    print()
    print(fdf.to_string(index=False))
    print()
    print(sc.pivot(index="criterion_en", columns="model", values="satisfied")
          .to_string())
    print()
    print(ess.to_string(index=False))


if __name__ == "__main__":
    main()
