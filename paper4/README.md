# paper4：第四次作业增量修订论文

**最新源文件：`main.tex`**。本次保留原论文全部章节、8张表、4.7三项经营建议，增加误差贡献分解、利润分解，修正必要表述。正式 PDF 为 `main.pdf`（14 页，无标注）；旧版 PDF/TeX 可在提交 d3828e1fa6603eec584d8bd772839352c3f21de3 中查阅。

## 编译
使用完整 TeX Live（XeLaTeX、ctex、booktabs、graphicx、caption、float、hyperref 等）：

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

本次已提供全部引用图及经核对的 14 页正式 PDF；重新编译时请核查 15 页上限和引用、图表排版。

## 图与表
- 图1 `figures/fig_model_comparison.png`：原测试集分档MAE和偏差；
- 图2 `figures/fig_pareto_incremental.png`：保留原三面板、点估计Pareto及结构清单，取消跨口径复杂度气泡大小；
- 图3 `figures/fig_gam_effects.png`：原GAM偏效应与描述性逐点带；
- 可选补充图 `figures/fig_replay_decomposition.png`：销量和平均成交收入/件分解（未插入论文）；
- 表1–8的原数值均保留。表6改为结构清单（不是通用可解释性评分）；其更新说明见 `experiments4/results/supplement_structure_checklist.csv`。

在项目根目录可运行 `python -m src4.revision_analysis` 和 `python -m src4.make_pareto_incremental` 复算、生成新图。原 `fig_pareto.png` 仅作为历史图保留，不再被主论文引用。

详细的修改说明、复现限制与提交检查见根目录 `README_本次修订与提交.md`。
