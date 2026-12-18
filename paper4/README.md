# paper4：A4 论文源文件

本目录是第四次作业的 LaTeX 源文件、编译后的 PDF 与两张图。论文为单栏 `ctexart`，11 页；表格与图中的数字均来自 `experiments4/results/` 的冻结 CSV/JSON，不手工改数。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 论文源文件；五节：场景与可解释性、数据/指标/选型、GAM 三要素、结果与讨论、结论 |
| `main.pdf` | 编译后的提交版 PDF（11 页） |
| `figures/fig_model_comparison.png` | 测试集分档 MAE 与偏差；源数据 `test_by_discount.csv`、`test_predictions.csv` |
| `figures/fig_gam_effects.png` | GAM 偏效应与 95% 逐点带；源数据 `partial_effects.csv` |

## 编译

在仓库根目录先确认图已生成：

```powershell
python -m src4.make_figures
```

然后在 `paper4/` 下编译两遍：

```powershell
cd paper4
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

需要 TeX Live 2025（XeLaTeX、ctex、booktabs、graphicx、caption、float、hyperref）。论文的表格 3、表 4 与两张图分别对应：

- 表 3：`test_metrics.csv`
- 表 4：`bootstrap_deltas.csv`
- 图 1：`test_by_discount.csv` 与 `test_predictions.csv`
- 图 2：`partial_effects.csv`

表 2 的验证集数字来自 `selection_candidates.csv`；正文的偏效应因子以 `partial_effects.csv` 为源，并在 `make_figures.py` 中按“原价/中位数/第 1 时段/BGL”归一化。正文没有把偏效应当作因果弹性；这一点在 1.3、2.2、4.4、4.5 与结论中反复限定。
