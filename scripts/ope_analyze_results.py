"""Summarise the OPE experiment outputs and draw the paper figures.

Reads only frozen outputs under ``experiments3/results/ope/`` and the logs in
``data/ope_experiments/``; the only model fitted here is the single kernel FQE
used for the interpretability panel (selected config, no test tuning).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src3.ope import episodes as ep  # noqa: E402
from src3.ope import features as ft  # noqa: E402
from src3.ope import fqe_engine as fe  # noqa: E402
from src3.ope import kernel_fqe as kf  # noqa: E402
from src3.ope import policies as pol  # noqa: E402
from src3.ope import simulator as sim  # noqa: E402

RES = ROOT / "experiments3" / "results" / "ope"
FIG = ROOT / "paper3" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TARGET_POLICIES = list(pol.TARGET_POLICIES)
ESTIMATORS = ["kernel_fqe", "linear_fqe", "ips", "snips"]
EPS_LIST = list(pol.EXPLORATION_RATES)
COLORS = {"kernel_fqe": "#1f4e79", "linear_fqe": "#2e8b57",
          "ips": "#b03a2e", "snips": "#d68910"}
LABELS = {"kernel_fqe": "Kernel FQE", "linear_fqe": "Linear FQE",
          "ips": "IPS", "snips": "SNIPS"}
POLICY_LABEL = {"fixed_09": "fixed 0.9", "time_rule": "time rule", "dynamic": "dynamic"}
TUNE_SEED = 20250601

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300,
})


def load_inputs() -> Dict[str, pd.DataFrame]:
    files = {
        "est": "estimates_long.csv", "met": "metrics_by_setting.csv",
        "truth": "ground_truth.csv", "rank": "ranking_accuracy.csv",
        "diag": "support_diagnostics.csv", "sel": "selected_hyperparams.csv",
        "vgrid": "validation_grid.csv", "manifest": "../ope_data_manifest.csv",
    }
    out = {}
    for k, f in files.items():
        p = (RES / f) if f.startswith("..") else (RES / f)
        if k == "manifest":
            p = sim.DATA_DIR / "ope_data_manifest.csv"
        out[k] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def action_support_tables(manifest: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Support by exploration rate from the logging manifest."""
    if manifest.empty:
        return pd.DataFrame(), pd.DataFrame()
    ag = manifest.groupby("exploration_rate").agg(
        n_logs=("seed", "nunique"), rows=("n_rows", "mean"), valid_rows=("n_valid", "mean"),
        valid_test=("n_valid_test", "mean"),
        coverage=("action_coverage_trainval", "mean"),
        share_10=("discount_10_share", "mean"), share_06=("discount_06_share", "mean"),
        share_05=("discount_05_share", "mean"), share_04=("discount_04_share", "mean"),
        mean_behavior_prob=("mean_action_prob", "mean"),
        waste_units=("units_waste", "mean"),
    ).reset_index()
    ag.to_csv(RES / "support_by_eps.csv", index=False)

    # richer action distribution + entropy from one representative log per eps
    rows = []
    for eps in EPS_LIST:
        f = sim.log_path(eps, TUNE_SEED)
        if not f.exists():
            continue
        d = pd.read_csv(f)
        v = d[(d.action_valid == 1) & (d.split != "test")]
        p = v.discount_rate.round(1).value_counts(normalize=True).sort_index()
        ent = float(-(p * np.log(p)).sum() / np.log(7))
        rec = {"exploration_rate": float(eps), "entropy_trainval": ent,
               "min_action_prob_trainval": float(v.action_prob.min())}
        for k, val in p.items():
            rec[f"share_{k:.1f}"] = float(val)
        rows.append(rec)
    dist = pd.DataFrame(rows)
    dist.to_csv(RES / "behavior_action_distribution.csv", index=False)
    return ag, dist


def main_tables(x: Dict[str, pd.DataFrame]) -> None:
    met, est, truth = x["met"], x["est"], x["truth"]
    if met.empty:
        return
    # mean estimate +- sd across seeds
    sm = est.groupby(["exploration_rate", "target_policy", "estimator"])["estimate"].agg(
        mean_est="mean", sd_est="std").reset_index()
    wide = sm.pivot_table(index=["exploration_rate", "target_policy"],
                          columns="estimator", values="mean_est")
    wsd = sm.pivot_table(index=["exploration_rate", "target_policy"],
                         columns="estimator", values="sd_est")
    tmap = dict(zip(truth["policy"], truth["true_mean_profit"]))
    rows = []
    for (eps, policy), r in wide.iterrows():
        rec = {"exploration_rate": eps, "target_policy": policy,
               "true_value": float(tmap[policy])}
        for e in ESTIMATORS:
            rec[f"mean_{e}"] = float(r.get(e, np.nan))
            rec[f"sd_{e}"] = float(wsd.loc[(eps, policy)].get(e, np.nan)) if (eps, policy) in wsd.index else np.nan
        sub = met[(met.exploration_rate == eps) & (met.target_policy == policy)]
        for e in ESTIMATORS:
            row = sub[sub.estimator == e]
            rec[f"bias_{e}"] = float(row.bias.iloc[0]) if len(row) else np.nan
            rec[f"rmse_{e}"] = float(row.rmse.iloc[0]) if len(row) else np.nan
            rec[f"coverage_{e}"] = float(row.coverage.iloc[0]) if len(row) else np.nan
        rows.append(rec)
    main = pd.DataFrame(rows)
    main.to_csv(RES / "table_main.csv", index=False)

    agg = met.groupby(["estimator", "exploration_rate"]).agg(
        mean_bias=("bias", "mean"), mean_abs_bias=("bias", lambda s: float(np.abs(s).mean())),
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"), max_rmse=("rmse", "max"),
        mean_variance=("variance", "mean"), mean_coverage=("coverage", "mean"),
        mean_runtime_s=("mean_runtime_s", "mean"),
        median_ess=("median_ess", "mean"),
    ).reset_index()
    agg.to_csv(RES / "table_by_estimator.csv", index=False)
    print("\n=== by estimator x eps (mean over target policies) ===")
    print(agg.round(2).to_string(index=False))
    print("\n=== main table (exploration x policy) ===")
    cols = ["exploration_rate", "target_policy", "true_value"] + \
        [f"mean_{e}" for e in ESTIMATORS]
    show = main[cols].copy()
    show["exploration_rate"] = show["exploration_rate"].map(lambda v: f"{v:.2f}")
    print(show.round(0).to_string(index=False))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_estimates(x: Dict[str, pd.DataFrame]) -> None:
    est, truth = x["est"], x["truth"]
    tmap = dict(zip(truth["policy"], truth["true_mean_profit"]))
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3), sharex=True)
    for i, (grp, ests) in enumerate([
            ("fqe", ["kernel_fqe", "linear_fqe"]), ("is", ["ips", "snips"])]):
        for j, policy in enumerate(TARGET_POLICIES):
            ax = axes[i, j]
            ax.axhline(tmap[policy], color="black", ls="--", lw=1.0,
                       label="simulator truth" if (i == 0 and j == 0) else None)
            for e in ests:
                g = (est[(est.target_policy == policy) & (est.estimator == e)]
                     .groupby("exploration_rate")["estimate"]
                     .agg(mean="mean", sd="std").reset_index())
                ax.errorbar(g.exploration_rate, g["mean"], yerr=g["sd"],
                            fmt="o-", color=COLORS[e], ms=4.5, lw=1.4, capsize=2.5,
                            label=LABELS[e] if (i == 0 and j == 0) or (i == 1 and j == 0) else None)
            ax.set_title(POLICY_LABEL[policy], fontsize=9)
            if j == 0:
                ax.set_ylabel("30-day profit estimate")
            if i == 1:
                ax.set_xlabel("Behavior exploration rate $\\varepsilon$")
            ax.set_xticks(EPS_LIST)
            ax.grid(axis="y", alpha=0.25)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 4))
    h, lab = axes[0, 0].get_legend_handles_labels()
    h2, lab2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, frameon=False, loc="lower center",
               ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "fig4_estimates_by_eps.png", bbox_inches="tight")
    plt.close(fig)


def fig_rmse(x: Dict[str, pd.DataFrame]) -> None:
    met = x["met"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=True)
    for ax, policy in zip(axes, TARGET_POLICIES):
        sub = met[met.target_policy == policy]
        for e in ESTIMATORS:
            g = sub[sub.estimator == e].sort_values("exploration_rate")
            ax.plot(g.exploration_rate, g.rmse, "o-", color=COLORS[e], ms=4.5, lw=1.4,
                    label=LABELS[e])
        ax.set_yscale("log")
        ax.set_title(POLICY_LABEL[policy], fontsize=9)
        ax.set_xlabel("Exploration rate $\\varepsilon$")
        ax.set_xticks(EPS_LIST)
        ax.grid(axis="y", alpha=0.25, which="both")
    axes[0].set_ylabel("RMSE (CNY, log scale)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_rmse_by_eps.png", bbox_inches="tight")
    plt.close(fig)


def fig_support(x: Dict[str, pd.DataFrame]) -> None:
    diag, manifest = x["diag"], x["manifest"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))

    # (a) behavior action distribution over discount levels
    ax = axes[0]
    if not manifest.empty:
        d = manifest.copy()
        cols = [("discount_04_share", "0.4", "#08306b"), ("discount_05_share", "0.5", "#2171b5"),
                ("discount_06_share", "0.6", "#6baed6")]
        xs = np.arange(len(EPS_LIST))
        bottom = np.zeros(len(EPS_LIST))
        deep_sum = d.groupby("exploration_rate")[["discount_04_share", "discount_05_share",
                                                  "discount_06_share"]].mean()
        for c, lab, col in cols:
            vals = deep_sum[c].reindex(EPS_LIST).to_numpy() * 100
            ax.bar(xs, vals, 0.55, bottom=bottom, color=col, label=f"discount {lab}")
            bottom += vals
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{e:.2f}" for e in EPS_LIST])
        ax.set_xlabel("Exploration rate $\\varepsilon$")
        ax.set_ylabel("Share of valid actions (%)")
        ax.set_title("(a) Deep-discount logging", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        ax.grid(axis="y", alpha=0.25)

    # (b) ESS of IPS/SNIPS weights
    ax = axes[1]
    if not diag.empty:
        est = x["est"]
        ise = est[est.estimator == "ips"]
        for policy in TARGET_POLICIES:
            g = ise[ise.target_policy == policy].groupby("exploration_rate")["ess"].median()
            ax.plot(g.index, g.values, "o-", ms=4.5, lw=1.4, label=POLICY_LABEL[policy])
        ax.set_yscale("log")
        ax.set_xticks(EPS_LIST)
        ax.set_xlabel("Exploration rate $\\varepsilon$")
        ax.set_ylabel("Median ESS (of 480 episodes)")
        ax.set_title("(b) Importance-weight ESS", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        ax.grid(axis="y", alpha=0.25, which="both")

    # (c) target-policy support on test logs
    ax = axes[2]
    if not diag.empty:
        dg = diag.groupby(["exploration_rate", "target_policy"])["share_target_prob_lt_0.05"].mean().reset_index()
        for policy in TARGET_POLICIES:
            g = dg[dg.target_policy == policy]
            ax.plot(g.exploration_rate, g["share_target_prob_lt_0.05"] * 100, "o-", ms=4.5, lw=1.4,
                    label=POLICY_LABEL[policy])
        ax.set_xticks(EPS_LIST)
        ax.set_xlabel("Exploration rate $\\varepsilon$")
        ax.set_ylabel("Share of test actions with\n$\\pi_t(a|s)<0.05$ (%)")
        ax.set_title("(c) Target-policy action support", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_support.png", bbox_inches="tight")
    plt.close(fig)


def fig_ranking(x: Dict[str, pd.DataFrame]) -> None:
    rank = x["rank"]
    if rank.empty:
        return
    agg = rank[rank.exploration_rate.notna()].copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
    xs = np.arange(len(EPS_LIST))
    width = 0.2
    for k, (ax, col, title) in enumerate([
            (axes[0], "top1_accuracy", "(a) Top-1 policy identification"),
            (axes[1], "exact_order_accuracy", "(b) Exact order of three policies")]):
        for i, e in enumerate(ESTIMATORS):
            vals = []
            for eps in EPS_LIST:
                row = agg[(agg.estimator == e) & (agg.exploration_rate == eps)]
                vals.append(float(row[col].iloc[0]) * 100 if len(row) else np.nan)
            ax.bar(xs + (i - 1.5) * width, vals, width, color=COLORS[e], label=LABELS[e])
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{e:.2f}" for e in EPS_LIST])
        ax.set_xlabel("Exploration rate $\\varepsilon$")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Accuracy across 10 seeds (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig4_ranking.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Interpretability: Q curves of the fitted kernel FQE
# ---------------------------------------------------------------------------

def _selected_kernel_cfg(sel: pd.DataFrame, eps: float, policy: str) -> kf.KernelConfig:
    row = sel[(sel.estimator == "kernel_fqe") & (sel.exploration_rate == eps)
              & (sel.target_policy == policy)]
    if row.empty:
        return kf.KernelConfig()
    r = row.iloc[0]
    return kf.KernelConfig(
        h_s=float(r["h_s"]), action_kernel=str(r["action_kernel"]),
        h_a=float(r["h_a"]) if pd.notna(r["h_a"]) else 0.2,
        cat_mode=str(r["cat_mode"]), lam=float(r["lam"]),
        n_landmarks=int(r["n_landmarks"]),
    )


def interpretability(x: Dict[str, pd.DataFrame], eps: float = 0.30, policy: str = "dynamic",
                     sku_id: str = "SOU") -> None:
    sel = x["sel"]
    if sel.empty:
        return
    cfg = _selected_kernel_cfg(sel, eps, policy)
    df = ft.add_state_features(pd.read_csv(sim.log_path(eps, TUNE_SEED), parse_dates=["date"]))
    d_fit = df[df["split"] != "test"]
    d_test = df[df["split"] == "test"].reset_index(drop=True)

    fit_t = ep.build_episode_tensors(d_fit)
    mean, std = ft.fit_scaler(fit_t.S[fit_t.valid])
    fit_ts = fit_t.with_state_scaled(mean, std)
    test_t = ep.build_episode_tensors(d_test)
    test_ts = test_t.with_state_scaled(mean, std)
    models, _ = fe.fit_fqe_backward(
        fit_ts, policy, kf.kernel_model_factory(cfg, base_seed=20250601))

    n_ep = test_ts.n_ep
    sku_code = ft.SKU_CODE[sku_id]
    sku_mask = test_ts.sku == sku_code
    # raw (unscaled) test states for interpretable medians
    states_raw = test_ts.S  # scaled; reconstruct raw via mean/std
    raw = test_ts.S * std[None, None, :] + mean[None, None, :]
    feat_names = list(test_ts.features)
    f_idx = {k: i for i, k in enumerate(feat_names)}

    def q_all(tensor_states_scaled: np.ndarray, sku_arr: np.ndarray, slot: int) -> np.ndarray:
        return models[slot].predict_all_actions(tensor_states_scaled, sku_arr)

    # greedy action distribution by inventory-pressure quartile for the SKU
    rows = []
    for t in range(7):
        m = sku_mask & test_ts.valid[:, t]
        if m.sum() < 20:
            continue
        s_scaled = test_ts.S[m, t, :]
        sk = test_ts.sku[m]
        q = q_all(s_scaled, sk, t)  # (n, 7)
        feas = test_ts.feasible[m, t, :]
        q_masked = np.where(feas, q, -np.inf)
        greedy = np.argmax(q_masked, axis=1)
        press = raw[m, t, f_idx["log_inv_pressure"]]
        qs = pd.qcut(press, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        for ql in qs.categories:
            sel_m = np.asarray(qs == ql)
            if sel_m.sum() == 0:
                continue
            vals, counts = np.unique(greedy[sel_m], return_counts=True)
            rows.append({"slot_id": t + 1, "pressure_quartile": str(ql),
                         "n": int(sel_m.sum()),
                         "mean_greedy_discount": float(pol.DISCOUNTS[greedy[sel_m]].mean()),
                         "share_no_discount": float(np.mean(greedy[sel_m] == 0)),
                         "share_deep_discount": float(np.mean(pol.DISCOUNTS[greedy[sel_m]] <= 0.6)),
                         "median_pressure": float(np.median(press[sel_m])),
                         **{f"share_action_{j}": float(np.mean(greedy[sel_m] == j))
                            for j in range(pol.N_ACTIONS)}})
    qdist = pd.DataFrame(rows)
    qdist.to_csv(RES / "q_greedy_by_pressure.csv", index=False)

    # representative-state Q curves: median state per slot x low/high pressure group
    curves = []
    for t in [0, 2, 4, 6]:
        m = sku_mask & test_ts.valid[:, t]
        press = raw[m, t, f_idx["log_inv_pressure"]]
        lo_thr, hi_thr = np.quantile(press, [0.25, 0.75])
        for label, grp in [("low_pressure", press <= lo_thr), ("high_pressure", press >= hi_thr)]:
            if grp.sum() == 0:
                continue
            med = np.median(raw[m, t, :][grp], axis=0)
            med_s = ((med - mean) / std)[None, :]
            q = models[t].predict_all_actions(med_s, np.array([sku_code]))[0]
            feas = test_ts.feasible[m, t, :][grp][0]
            for j in range(pol.N_ACTIONS):
                curves.append({
                    "slot_id": t + 1, "group": label, "action": j,
                    "discount_rate": float(pol.DISCOUNTS[j]),
                    "feasible": int(bool(test_ts.feasible[sku_mask, t, :][0][j])),
                    "q_value": float(q[j]),
                    "n_group": int(grp.sum()),
                })
    cur = pd.DataFrame(curves)
    cur.to_csv(RES / "q_curves_pressure.csv", index=False)

    # partial-dependence sensitivity of max feasible Q to each state feature
    sens = []
    base_slot = 2  # slot 3
    m = sku_mask & test_ts.valid[:, base_slot]
    med_raw = np.median(raw[m, base_slot, :], axis=0)
    feas_sku = test_ts.feasible[sku_mask, base_slot, :][0]
    q0 = models[base_slot].predict_all_actions(
        ((med_raw - mean) / std)[None, :], np.array([sku_code]))[0]
    for k in feat_names:
        j = f_idx[k]
        variants = []
        for qv in (0.10, 0.90):
            v = med_raw.copy()
            v[j] = np.quantile(raw[m, base_slot, j], qv)
            variants.append(((v - mean) / std)[None, :])
        qa = models[base_slot].predict_all_actions(variants[0], np.array([sku_code]))[0]
        qb = models[base_slot].predict_all_actions(variants[1], np.array([sku_code]))[0]
        qa = np.where(feas_sku, qa, np.nan)
        qb = np.where(feas_sku, qb, np.nan)
        best_a = int(np.nanargmax(qa))
        best_b = int(np.nanargmax(qb))
        sens.append({
            "feature": k,
            "q_change_best": float(np.nanmax(qb) - np.nanmax(qa)),
            "q_change_signed": float(np.nanmax(qb) - np.nanmax(qa)),
            "greedy_discount_q10": float(pol.DISCOUNTS[best_a]),
            "greedy_discount_q90": float(pol.DISCOUNTS[best_b]),
            "spread_q10": float(np.nanmax(qa) - np.nanmin(qa)),
            "spread_q90": float(np.nanmax(qb) - np.nanmin(qb)),
        })
    sd = pd.DataFrame(sens).sort_values("spread_q90", key=lambda s: s.abs(), ascending=False)
    sd.to_csv(RES / "q_partial_dependence.csv", index=False)

    # Figure: Q curves vs discount for low/high pressure representative states
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.45), sharey=False)
    for ax, t in zip(axes, [0, 2, 4, 6]):
        sub = cur[cur.slot_id == t + 1]
        for label, col, ls in [("low_pressure", "#1f4e79", "-"),
                               ("high_pressure", "#b03a2e", "--")]:
            g = sub[sub.group == label].sort_values("discount_rate", ascending=False)
            g_feas = g[g.feasible == 1]
            ax.plot(g_feas.discount_rate, g_feas.q_value, ls, marker="o", ms=3.5, lw=1.4,
                    color=col, label=label.replace("_", " "))
        ax.set_title(f"Slot {t + 1}", fontsize=9)
        ax.set_xlabel("Discount rate $a$")
        ax.invert_xaxis()
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("$\\hat Q_t(s,a)$ (SOU, CNY)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_q_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Figure: sensitivity bar chart + greedy discount by pressure quartile
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    sd = sd.copy()
    sd["influence"] = np.maximum(sd["q_change_best"].abs(),
                                 (sd["spread_q90"] - sd["spread_q10"]).abs())
    act = sd[sd["influence"] > 0.1].sort_values("influence", ascending=False).head(8).iloc[::-1]
    ax.barh(np.arange(len(act)), act["influence"].to_numpy(), color="#5b8db8", height=0.62)
    ax.set_yticks(np.arange(len(act)))
    ax.set_yticklabels(act["feature"].tolist(), fontsize=7)
    ax.set_xlabel("State influence on Q (CNY): $|\\Delta\\max_a \\hat Q_3|$ or $|\\Delta$Q spread$|$")
    ax.set_title("(a) State influence on Q (q10$\\to$q90)", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax = axes[1]
    if not qdist.empty:
        sub = qdist[qdist.slot_id == 6]
        xs = np.arange(len(sub))
        no_disc = sub["share_action_0"].to_numpy() * 100
        mild = (sub["share_action_1"] + sub["share_action_2"] + sub["share_action_3"]).to_numpy() * 100
        deep = (sub["share_action_4"] + sub["share_action_5"] + sub["share_action_6"]).to_numpy() * 100
        ax.bar(xs, no_disc, 0.62, color="#d6e6f2", label="discount 1.0")
        ax.bar(xs, mild, 0.62, bottom=no_disc, color="#5b8db8", label="0.7--0.9")
        ax.bar(xs, deep, 0.62, bottom=no_disc + mild, color="#1f4e79", label="$\\leq$0.6")
        for i, n_i in enumerate(sub["n"].to_numpy()):
            ax.text(i, 102, f"n={int(n_i)}", ha="center", fontsize=6.5, color="#555555")
        ax.set_xticks(xs)
        ax.set_xticklabels(sub["pressure_quartile"].tolist())
        ax.set_ylim(0, 112)
        ax.set_xlabel("Inventory-pressure quartile (slot 6)")
        ax.set_ylabel("Share of greedy actions (%)")
        ax.set_title("(b) Learned greedy policy vs pressure", fontsize=9)
        ax.legend(frameon=False, fontsize=6.5, loc="upper center",
                  bbox_to_anchor=(0.5, -0.24), ncol=3,
                  handlelength=1.0, columnspacing=0.8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_q_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    print(f"interpretability: cfg={cfg}; wrote q_*.csv and figures")


def main() -> None:
    x = load_inputs()
    action_support_tables(x["manifest"])
    main_tables(x)
    if not x["est"].empty:
        fig_estimates(x)
        fig_rmse(x)
        fig_support(x)
        fig_ranking(x)
    if not x["sel"].empty:
        interpretability(x)
    print("wrote figures:", sorted(p.name for p in FIG.glob("fig4_*.png")))


if __name__ == "__main__":
    main()
