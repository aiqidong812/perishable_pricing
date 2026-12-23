# 第四次作业：原文保留式增量修订（完整项目）

## 直接提交前需要做什么

**当前最终论文源文件是 `paper4/main.tex`。** 最终整合以远端 `assignment4` 的 PR #3（`d6b5de1`）为队友修改基础，并合并审计提交 `ea86816` 的 `replay_v2` 与统计审计结果；保留四次作业原始代码、数据、前三次论文与队友的误差分解、结构清单、图表和补充材料。正式稿为 `paper4/main.pdf`（15 页，无标注），对应最终 `paper4/main.tex`。

已提供经编译并核对为 15 页的正式 PDF。若需重新编译，请在完整 TeX 环境进入 `paper4` 目录执行两次：

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

或将整个 `paper4` 目录上传到原 Overleaf / TeX 工程，选择 XeLaTeX。新图已生成，不需要先运行任何 Python 代码。编译后请确认 `main.pdf` 页数不超过15、图表/公式/引用无溢出，并打开 PDF 检查。为了给新增分析留出空间，行距从1.22微调至1.18，图2更紧凑；本次提供的正式稿为 15 页，符合 15 页上限。

## 审阅稿修改落实情况

- 保留原论文全部5章与各级小节、全部8张表、原始实验结果、参考文献与4.7三项经营建议。
- 4.2：通过2,705条逐行预测复算，新增五模型指标核查及分折扣档MSE贡献分析。GAM对LightGBM的整体MSE降幅中，4折33条记录贡献约70%；不能将其解释成普遍显著改善。
- 4.4：保留原三面板图、五组非支配集、C1–C4清单及ESS整表；将四项计数明确定义为模型形式清单（非通用可解释性排名）。图2散点大小统一，保留原误差棒与原数值；修正OLS区间可另行计算但未导出、GAM分解在连接函数尺度、LL的ESS是原始核权重等口径。
- 4.7：保留队友的回放策略、销量/每件成交收入分解与限制，但将数字替换为 `replay_v2` 的 50 种子修正滚动预测结果（每个策略独立维护历史；状态核验 23,520 条最大误差 0.0）。`tiered_rule` 平均仿真利润最高（70,866.2 元），护栏 GAM 第二（70,467.8 元）；护栏 GAM − 护栏 LightGBM = +1,797.5 元（95% CI [1,753.6, 1,841.4]，50/50 种子为正）。回放预测 MAE 为 GAM 1.921 对 LightGBM 1.707，同状态折扣选择分歧率 85.1%；利润差来自折扣动作与销量—报废—缺货路径，而非预测更准。利润统一称为“扣除固定制作成本 57,434.4 元后的仿真利润”，不称完整净利润；50 种子只覆盖固定仿真器、模型和策略形式下的需求随机性。
- 局部修正原文中关于输入特征一致、EDF、Poisson条件方差、惩罚矩阵、加速、统计差异、因果推断和库存消融的表述，不改原模型训练过程、不改变冻结选参或测试判定。
- 摘要和结论同步新增内容。保留原来的章节、主要段落及研究逻辑，没有采用此前大幅精简版本。

## 新增的可复算文件

在项目根目录运行以下命令（依赖 numpy、pandas、matplotlib）：

```bash
python -m src4.revision_analysis
python -m src4.make_pareto_incremental
```

这两个脚本仅读取已有结果，不重新训练，不覆盖任何原冻结文件。生成：

- `experiments4/results/supplement_error_decomposition.csv`：各折扣档对 MAE、MSE 差异的贡献；
- `experiments4/results/supplement_replay_quantity_price.csv`：各策略反推销量与平均成交收入（及由报废率舍入产生的销量/收入范围）；
- `experiments4/results/supplement_replay_decomposition.csv`：队友原单种子回放的四组销量贡献、成交收入/件贡献与利润差（历史补充；最终 50 种子口径以 `experiments4/results/replay_v2/` 与论文表 8 为准）；
- `experiments4/results/supplement_structure_checklist.csv`：保留原C1–C4计数，修正判据和证据解释；
- `paper4/figures/fig_pareto_incremental.png`：新版图2（论文直接引用）；
- `paper4/figures/fig_replay_decomposition.png`：用于验证和汇报的可选补充图（论文不额外占页）。

原 `make_pareto.py`、`fig_pareto.png` 和原始 CSV 保留为历史产物；本次图2生成只使用 `make_pareto_incremental.py`。原文件均不应手工改数。

## 完整复现注意事项

原始项目ZIP中 A/B 数据哈希与冻结配置的差异源于LF/CRLF换行（将LF转换回CRLF后哈希与原冻结值完全匹配）；本次保持原始ZIP内容不变。若需全量重训，在副本中按原依赖及换行口径复现，不改冻结配置。本次无需重训，直接复算已保存的逐行预测和回放汇总。请勿重复运行旧输出脚本来替代本次补充分析。
