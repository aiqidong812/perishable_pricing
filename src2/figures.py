"""Figures for assignment 2 (journal style, read results directly)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

for _fp in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
]:
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments2"
FIG = ROOT / "figures"
BLUE, GREY, ORANGE, TEAL = "#2C5F8A", "#8D99A6", "#C0713C", "#2A8C7A"

main = pd.read_csv(OUT / "tables" / "main_results.csv")
samp = pd.read_csv(OUT / "sample_size.csv")
grp = pd.read_csv(OUT / "group_errors.csv")
summary = json.load(open(OUT / "results.json", encoding="utf-8"))
local = summary["best_local_by_val"]

# ---- Figure 1: main MAE + sample size
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
ax = axes[0]
order = main.sort_values("test_MAE")
ax.bar(order.model, order.test_MAE, color=[BLUE if m == "GBM" else GREY for m in order.model], width=0.55)
for i, v in enumerate(order.test_MAE):
    ax.text(i, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_ylabel("测试集 MAE（件/时段）")
ax.set_title("(a) 测试集平均绝对误差", loc="left")
ax.set_ylim(0, order.test_MAE.max() * 1.18)

ax = axes[1]
for m, style in [("GBM", "-o"), ("KNN", "--s"), ("KERNEL", "-.^"), ("PART", ":d")]:
    s = samp[samp.model == m].sort_values("train_days")
    if len(s):
        ax.plot(s.train_days, s.test_MAE, style, ms=3.2, lw=1.1, label=m)
ax.set_xlabel("训练天数")
ax.set_ylabel("测试集 MAE（件/时段）")
ax.set_title("(b) 训练样本规模敏感性", loc="left")
ax.legend(frameon=False, ncol=2)
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig2_pred.png", bbox_inches="tight")
plt.close(fig)

# ---- Figure 2: group MAE by SKU
sku = grp[grp.group_by == "sku_id"]
piv = sku.pivot(index="group", columns="model", values="MAE").sort_values("GBM")
sku_cn = {"BAG": "法棍", "BGL": "贝果", "CAK": "蛋糕", "CRO": "可颂",
          "DAN": "丹麦", "SAN": "三明治", "SOU": "欧包", "TOA": "吐司"}
fig, ax = plt.subplots(figsize=(6.4, 2.3))
x = np.arange(len(piv))
ax.bar(x - 0.19, piv["GBM"], 0.36, color=BLUE, label="全局 GBM")
ax.bar(x + 0.19, piv[local], 0.36, color=ORANGE, label=f"局部 {local}")
ax.set_xticks(x)
ax.set_xticklabels([sku_cn.get(k, k) for k in piv.index])
ax.set_ylabel("测试集 MAE（件/时段）")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig2_sku.png", bbox_inches="tight")
plt.close(fig)

# ---- Figure 3: pricing replay (cost-conserved, journal style)
pr = pd.read_csv(OUT / "pricing_results.csv")
order = pr.sort_values("profit", ascending=False)
fig, ax = plt.subplots(figsize=(7.2, 2.55))
names = {
    "tiered_rule": "时段护栏\n+库存分档",
    "guardrail_gbm": "晚市护栏\n+GBM",
    "status_quo": "现状 8 折\n(17时起)",
    "guardrail_knn": "晚市护栏\n+KNN",
    "logged": "日志行为\n策略",
    "myopic_knn": "全天短视\n+KNN",
    "myopic_part": "全天短视\n+分割",
    "myopic_gbm": "全天短视\n+GBM",
    "myopic_kernel": "全天短视\n+核估计",
}
colors = []
for p in order.policy:
    if p == "tiered_rule":
        colors.append(TEAL)
    elif p.startswith("guardrail_"):
        colors.append(BLUE)
    elif p in ("status_quo", "logged"):
        colors.append(GREY)
    else:
        colors.append(ORANGE)

ax.bar([names.get(p, p) for p in order.policy], order.profit / 1000, color=colors, width=0.58)
for i, v in enumerate(order.profit / 1000):
    ax.text(i, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
ax.set_ylabel("30 天累计利润（千元）")
ax.set_ylim(55, (order.profit.max() / 1000) * 1.11)
legend_handles = [
    Patch(facecolor=TEAL, label="库存分档规则"),
    Patch(facecolor=BLUE, label="晚市护栏 + 模型"),
    Patch(facecolor=GREY, label="基线策略"),
    Patch(facecolor=ORANGE, label="全天短视 + 模型"),
]
ax.legend(handles=legend_handles, frameon=False, ncol=4, loc="upper right", fontsize=7)
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig2_pricing.png", bbox_inches="tight")
plt.close(fig)
print("figures saved", local)
