# paper4：A4 论文源文件

本目录是第四次作业的 LaTeX 源文件、编译后的 PDF 与三张图。论文为单栏 `ctexart`，14 页；表格与图中的数字均来自 `experiments4/results/` 的冻结 CSV/JSON，不手工改数。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 论文源文件；五节：场景与可解释性、数据/指标/选型、GAM 三要素、结果与讨论、结论 |
| `main.pdf` | 编译后的提交版 PDF（14 页） |
| `figures/fig_model_comparison.png` | 图 1：测试集分档 MAE 与偏差；源数据 `test_by_discount.csv`、`test_predictions.csv` |
| `figures/fig_pareto.png` | 图 2：多目标前沿与被支配情形；源数据 `pareto_metrics.csv`、`pareto_frontier.csv` |
| `figures/fig_gam_effects.png` | 图 3：GAM 偏效应与 95% 逐点带；源数据 `partial_effects.csv` |

## 编译

在仓库根目录先确认图已生成：

```powershell
python -m src4.make_figures
python -m src4.make_pareto
```

然后在 `paper4/` 下编译两遍：

```powershell
cd paper4
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

需要 TeX Live 2025（XeLaTeX、ctex、booktabs、graphicx、caption、float、hyperref）。论文的表与图对应关系：

- 表 1：`data/processed/bakery_pricing_log.csv` 的切分统计
- 表 2：`selection_candidates.csv`
- 表 3：`test_metrics.csv`
- 表 4：`bootstrap_deltas.csv`
- 表 5：`pareto_frontier.csv`（五组目标下的非支配集）
- 表 6：`ess_by_discount.csv`（NW/LL 各折扣档 ESS 与最大权重）
- 表 7：`gam_replay_results.csv`（30 天成本守恒回放）
- 图 1：`test_by_discount.csv` 与 `test_predictions.csv`
- 图 2：`pareto_metrics.csv` 与 `pareto_frontier.csv`
- 图 3：`partial_effects.csv`

表 2 的验证集数字来自 `selection_candidates.csv`；正文的偏效应因子以 `partial_effects.csv` 为源，并在 `make_figures.py` 中按“原价/中位数/第 1 时段/BGL”归一化。正文没有把偏效应当作因果弹性；这一点在 1.3、2.2、4.5、4.6 与结论中反复限定。

## 4.4 节（多目标比较）的性质

图 2、表 5 与表 6 由 `src4/make_pareto.py` 只读冻结结果生成，不重新拟合任何模型，也不改动任何冻结文件。它是冻结测试评价之后追加的事后可视化：不改变判定，不参与第 4.2–4.3 节的任何结论。气泡面积使用“有效自由度当量”，四个模型的口径不同（OLS 为系数个数、GAM 为总 EDF、NW/LL 为逐点 ESS 均值、LightGBM 为叶节点数上界），图注与正文均已注明，不能读成复杂度排序。

## 4.7 节回放的性质

30 天定价回放（表 7）同样是冻结评价之后追加的事后探索性分析：脚本 `src4/replay_gam.py` 按冻结配置重新拟合两个模型，但“晚市护栏”这一策略形式是在看到预测结果之后提出的，因此不作为预注册证据。论文 4.7 节与摘要都已写明这一限定。
