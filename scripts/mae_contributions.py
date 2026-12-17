"""Decompose overall MAE changes into discount-scenario contributions for B and C.

Inputs are the frozen row-level predictions; no model is fitted or rerun.
Run from the repository root:
    python scripts/mae_contributions.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments3" / "results"
OUTPUT_CSV = RESULTS / "mae_contributions.csv"
OUTPUT_FIGURE = ROOT / "paper3" / "figures" / "fig3_mae_contributions.png"

VERSIONS = {
    "B": RESULTS,
    "C": RESULTS / "version_c",
}
GROUPS = [
    {"key": "a04", "label": "4 折", "rates": (0.4,), "metric": "a04_MAE"},
    {"key": "a05_a06", "label": "5/6 折", "rates": (0.5, 0.6), "metric": "a56_MAE"},
    {"key": "interior", "label": "7 折至原价", "rates": (0.7, 0.8, 0.9, 1.0), "metric": "interior_MAE"},
]
REQUIRED_COLUMNS = {
    "discount_rate", "action_valid", "demand_realized", "pred_nw", "pred_ll",
}


def configure_chinese_font() -> None:
    """Select an installed CJK font instead of relying on platform defaults."""
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = (
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP",
        "Source Han Sans SC", "WenQuanYi Zen Hei", "Arial Unicode MS",
    )
    selected = next((name for name in candidates if name in available), None)
    if selected is None:
        raise RuntimeError(f"No CJK font found; tried: {', '.join(candidates)}")
    plt.rcParams.update({
        "font.family": selected,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
    })


def decompose(version: str, result_dir: Path) -> tuple[list[dict], dict]:
    """Calculate contributions from raw predictions and reconcile frozen metrics."""
    predictions = pd.read_csv(result_dir / "test_predictions.csv", encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS.difference(predictions.columns)
    if missing:
        raise ValueError(f"{version}: missing columns {sorted(missing)}")
    if predictions[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(f"{version}: null values in required prediction columns")
    if not predictions["action_valid"].eq(1).all():
        raise ValueError(f"{version}: test_predictions contains invalid action rows")

    observed_rates = set(predictions["discount_rate"].round(1).unique())
    expected_rates = {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}
    if observed_rates != expected_rates:
        raise ValueError(f"{version}: unexpected discount rates {sorted(observed_rates)}")

    y = predictions["demand_realized"].to_numpy(dtype=float)
    pred_nw = predictions["pred_nw"].to_numpy(dtype=float)
    pred_ll = predictions["pred_ll"].to_numpy(dtype=float)
    error_nw = np.abs(pred_nw - y)
    error_ll = np.abs(pred_ll - y)
    rates = predictions["discount_rate"].round(1).to_numpy()
    n_total = len(predictions)
    overall_nw = float(error_nw.mean())
    overall_ll = float(error_ll.mean())
    overall_delta = overall_ll - overall_nw

    frozen = pd.read_csv(result_dir / "main_results.csv", encoding="utf-8-sig").set_index("model")
    for model, observed in (("NW", overall_nw), ("LL", overall_ll)):
        expected = float(frozen.loc[model, "overall_MAE"])
        if not np.isclose(observed, expected, rtol=0, atol=1e-12):
            raise AssertionError(f"{version} {model}: overall MAE {observed} != {expected}")
    if int(frozen.loc["NW", "n"]) != n_total or int(frozen.loc["LL", "n"]) != n_total:
        raise AssertionError(f"{version}: row count differs from main_results.csv")

    rows: list[dict] = []
    masks: dict[str, np.ndarray] = {}
    for group in GROUPS:
        mask = np.isin(rates, group["rates"])
        masks[group["key"]] = mask
        n_group = int(mask.sum())
        if n_group == 0:
            raise ValueError(f"{version} {group['key']}: empty group")
        mae_nw = float(error_nw[mask].mean())
        mae_ll = float(error_ll[mask].mean())
        for model, observed in (("NW", mae_nw), ("LL", mae_ll)):
            expected = float(frozen.loc[model, group["metric"]])
            if not np.isclose(observed, expected, rtol=0, atol=1e-12):
                raise AssertionError(
                    f"{version} {model} {group['key']}: MAE {observed} != {expected}"
                )
        delta = mae_ll - mae_nw
        rows.append({
            "version": version,
            "scenario": group["key"],
            "scenario_label": group["label"],
            "discount_rates": "/".join(f"{rate:.1f}" for rate in group["rates"]),
            "n": n_group,
            "N": n_total,
            "sample_share": n_group / n_total,
            "mae_nw": mae_nw,
            "mae_ll": mae_ll,
            "delta_mae_ll_minus_nw": delta,
            "contribution_to_overall_delta": n_group / n_total * delta,
        })

    combined_mask = np.logical_or.reduce(list(masks.values()))
    if not combined_mask.all():
        raise AssertionError(f"{version}: groups do not cover every test row")
    contribution_sum = float(sum(row["contribution_to_overall_delta"] for row in rows))
    reconciliation_error = contribution_sum - overall_delta
    if not np.isclose(contribution_sum, overall_delta, rtol=0, atol=1e-12):
        raise AssertionError(f"{version}: contribution reconciliation failed")

    largest_loss = max(rows, key=lambda row: row["contribution_to_overall_delta"])
    for row in rows:
        row.update({
            "overall_mae_nw": overall_nw,
            "overall_mae_ll": overall_ll,
            "overall_delta_mae": overall_delta,
            "contribution_sum": contribution_sum,
            "reconciliation_error": reconciliation_error,
            "largest_loss_scenario": largest_loss["scenario"],
        })
    summary = {
        "version": version,
        "scenario": "overall",
        "scenario_label": "整体",
        "discount_rates": "0.4/0.5/0.6/0.7/0.8/0.9/1.0",
        "n": n_total,
        "N": n_total,
        "sample_share": 1.0,
        "mae_nw": overall_nw,
        "mae_ll": overall_ll,
        "delta_mae_ll_minus_nw": overall_delta,
        "contribution_to_overall_delta": overall_delta,
        "overall_mae_nw": overall_nw,
        "overall_mae_ll": overall_ll,
        "overall_delta_mae": overall_delta,
        "contribution_sum": contribution_sum,
        "reconciliation_error": reconciliation_error,
        "largest_loss_scenario": largest_loss["scenario"],
    }
    return rows, summary


def signed(value: float) -> str:
    """Format a signed contribution with a readable Unicode minus."""
    return f"{value:+.5f}".replace("-", "−")


def draw_panel(ax, version: str, rows: list[dict], summary: dict) -> None:
    """Draw one truncated-axis MAE waterfall panel."""
    start = summary["overall_mae_nw"]
    contributions = [row["contribution_to_overall_delta"] for row in rows]
    cumulative = [start]
    for contribution in contributions:
        cumulative.append(cumulative[-1] + contribution)
    final = summary["overall_mae_ll"]
    if not np.isclose(cumulative[-1], final, rtol=0, atol=1e-12):
        raise AssertionError(f"{version}: waterfall does not end at frozen LL MAE")

    levels = [start, *cumulative]
    span = max(levels) - min(levels)
    padding = max(span * 0.22, 0.0025)
    ax.set_ylim(min(levels) - padding * 0.75, max(levels) + padding * 1.55)
    ax.set_xlim(-0.6, 4.6)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.grid(axis="y", color="#D9DEE5", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)

    total_color = "#4C78A8"
    improvement_color = "#2A9D8F"
    loss_color = "#E76F51"
    width = 0.60

    ax.bar(0, start, width=width, color=total_color, zorder=3)
    ax.text(0, start + padding * 0.13, f"{start:.4f}", ha="center", va="bottom",
            color=total_color, fontweight="bold", fontsize=10)
    ax.plot([width / 2, 1 - width / 2], [start, start], color="#8B939E",
            linewidth=0.9, linestyle="--", zorder=2)

    for index, (row, contribution) in enumerate(zip(rows, contributions), start=1):
        before = cumulative[index - 1]
        after = cumulative[index]
        color = improvement_color if contribution < 0 else loss_color
        bottom = min(before, after)
        ax.bar(index, abs(contribution), width=width, bottom=bottom, color=color, zorder=3)
        label_y = after - padding * 0.18 if contribution < 0 else after + padding * 0.13
        label_va = "top" if contribution < 0 else "bottom"
        ax.text(index, label_y, signed(contribution), ha="center", va=label_va,
                color=color, fontweight="bold", fontsize=10)
        if index < 3:
            ax.plot([index + width / 2, index + 1 - width / 2], [after, after],
                    color="#8B939E", linewidth=0.9, linestyle="--", zorder=2)
        else:
            ax.plot([index + width / 2, 4 - width / 2], [after, after],
                    color="#8B939E", linewidth=0.9, linestyle="--", zorder=2)

    ax.bar(4, final, width=width, color=total_color, zorder=3)
    ax.text(4, final + padding * 0.13, f"{final:.4f}", ha="center", va="bottom",
            color=total_color, fontweight="bold", fontsize=10)

    labels = ["NW 整体"]
    for row in rows:
        labels.append(f"{row['scenario_label']}\n{row['n']} 行\n{row['sample_share']:.2%}")
    labels.append("LL 整体")
    ax.set_xticks(range(5), labels)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_ylabel("整体 MAE（件/时段）")
    largest_loss = max(rows, key=lambda row: row["contribution_to_overall_delta"])
    ax.set_title(
        f"({'a' if version == 'B' else 'b'}) 版本 {version}："
        f"{largest_loss['scenario_label']}是最大损失来源",
        fontsize=12,
        pad=10,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def make_figure(all_rows: dict[str, list[dict]], summaries: dict[str, dict]) -> None:
    configure_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    for ax, version in zip(axes, ("B", "C")):
        draw_panel(ax, version, all_rows[version], summaries[version])
    fig.suptitle("局部线性核的深折收益为何未能转化为整体预测收益？",
                 fontsize=16, fontweight="bold", y=0.98)
    fig.legend(handles=[
        Patch(facecolor="#2A9D8F", label="改善（负贡献）"),
        Patch(facecolor="#E76F51", label="损失（正贡献）"),
        Patch(facecolor="#4C78A8", label="整体 MAE"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=3, frameon=False)
    fig.text(0.5, 0.015,
             "贡献＝样本占比×（LL 分档 MAE－NW 分档 MAE）；纵轴截断以显示微小变化，柱签为未截断数值。",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.055, 1, 0.86), w_pad=3.0)
    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIGURE, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    all_rows: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    output_rows: list[dict] = []
    for version, result_dir in VERSIONS.items():
        rows, summary = decompose(version, result_dir)
        all_rows[version] = rows
        summaries[version] = summary
        output_rows.extend([*rows, summary])

    output = pd.DataFrame(output_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig", float_format="%.12f")
    make_figure(all_rows, summaries)

    display_columns = [
        "version", "scenario_label", "n", "sample_share", "delta_mae_ll_minus_nw",
        "contribution_to_overall_delta", "reconciliation_error",
    ]
    print(output[display_columns].round(8).to_string(index=False))
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Figure: {OUTPUT_FIGURE}")


if __name__ == "__main__":
    main()
