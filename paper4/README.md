# paper4：第四次作业最终整合论文

**最新源文件：`main.tex`**。最终版保留 PR #3 的原论文全部章节、8 张表、4.7 三项经营建议、误差贡献分解、销量与成交收入分解、结构清单及补充材料，并整合 `replay_v2` 的 50 种子策略回放、Poisson 过度离散诊断、扩展 λ 网格与信息边界审计。正式 PDF 为 `main.pdf`（15 页，无标注）；旧版 PDF/TeX 可在 Git 历史中查阅。

## 编译
使用完整 TeX Live（XeLaTeX、ctex、booktabs、graphicx、caption、float、hyperref 等）：

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

本次已提供全部引用图及经核对的 15 页正式 PDF；重新编译时请核查 15 页上限和引用、图表排版。

## 图与表
- 图1 `figures/fig_model_comparison.png`：原测试集分档MAE和偏差；
- 图2 `figures/fig_pareto_incremental.png`：保留原三面板、点估计Pareto及结构清单，取消跨口径复杂度气泡大小；
- 图3 `figures/fig_gam_effects.png`：GAM 偏效应与 Poisson 模型型描述性带（未校正过度离散，不是校准 95% 区间）；
- 历史补充图 `figures/fig_replay_decomposition.png`：队友 PR #3 的单种子销量/成交收入分解，未插入论文；最终 50 种子回放见 `experiments4/results/replay_v2/` 与表 8；
- 表 1–7 保留原数值；表 8 已由旧单种子回放更新为 `replay_v2` 的 50 种子配对结果。表 6 为自定结构清单（不是通用可解释性评分）；C2 仅表示结构上可导出，校准区间口径五模型均为 0。

在项目根目录可运行 `python -m src4.revision_analysis` 和 `python -m src4.make_pareto_incremental` 复算、生成新图。原 `fig_pareto.png` 仅作为历史图保留，不再被主论文引用。

详细的修改说明、复现限制与提交检查见根目录 `README_本次修订与提交.md`。
