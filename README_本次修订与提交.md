# 第四次作业：原文保留式增量修订（完整项目）

## 直接提交前需要做什么

**当前最终论文源文件是 `paper4/main.tex`。** 本次提交以 assignment4 原有项目为基础，保留四次作业的原始代码、数据、实验与前三次论文。旧版 PDF 与 TeX 可在提交 d3828e1fa6603eec584d8bd772839352c3f21de3 中查阅。正式稿为 `paper4/main.pdf`（14 页，无标注），对应本次 `paper4/main.tex`。

已提供经编译并核对为 14 页的正式 PDF。若需重新编译，请在完整 TeX 环境进入 `paper4` 目录执行两次：

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

或将整个 `paper4` 目录上传到原 Overleaf / TeX 工程，选择 XeLaTeX。新图已生成，不需要先运行任何 Python 代码。编译后请确认 `main.pdf` 页数不超过15、图表/公式/引用无溢出，并打开 PDF 检查。为了给新增分析留出空间，行距从1.22微调至1.18，图2更紧凑；本次提供的正式稿为 14 页，符合 15 页上限。

## 审阅稿修改落实情况

- 保留原论文全部5章与各级小节、全部8张表、原始实验结果、参考文献与4.7三项经营建议。
- 4.2：通过2,705条逐行预测复算，新增五模型指标核查及分折扣档MSE贡献分析。GAM对LightGBM的整体MSE降幅中，4折33条记录贡献约70%；不能将其解释成普遍显著改善。
- 4.4：保留原三面板图、五组非支配集、C1–C4清单及ESS整表；将四项计数明确定义为模型形式清单（非通用可解释性排名）。图2散点大小统一，保留原误差棒与原数值；修正OLS区间可另行计算但未导出、GAM分解在连接函数尺度、LL的ESS是原始核权重等口径。
- 4.7：保留原回放策略、数字与限制，新增销量/每件成交收入的对称利润分解。制作成本固定，利润差等于收入差；GAM加护栏的净增利润约10,287元。销量由四位小数的报废率近似反推，成交收入含商品构成影响，不能解释为因果价格效应。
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
- `experiments4/results/supplement_replay_decomposition.csv`：四组策略的销量贡献、成交收入/件贡献、净利润差；
- `experiments4/results/supplement_structure_checklist.csv`：保留原C1–C4计数，修正判据和证据解释；
- `paper4/figures/fig_pareto_incremental.png`：新版图2（论文直接引用）；
- `paper4/figures/fig_replay_decomposition.png`：用于验证和汇报的可选补充图（论文不额外占页）。

原 `make_pareto.py`、`fig_pareto.png` 和原始 CSV 保留为历史产物；本次图2生成只使用 `make_pareto_incremental.py`。原文件均不应手工改数。

## 完整复现注意事项

原始项目ZIP中 A/B 数据哈希与冻结配置的差异源于LF/CRLF换行（将LF转换回CRLF后哈希与原冻结值完全匹配）；本次保持原始ZIP内容不变。若需全量重训，在副本中按原依赖及换行口径复现，不改冻结配置。本次无需重训，直接复算已保存的逐行预测和回放汇总。请勿重复运行旧输出脚本来替代本次补充分析。
