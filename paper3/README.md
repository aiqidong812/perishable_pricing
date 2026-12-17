# paper3

按调整要求（`adjustment_prompt.docx`）重写后的第三次作业论文：**稀疏价格动作下的动态定价策略价值评估——基于核岭回归的 Fitted Q Evaluation**。五节结构与原论文一致：应用场景与问题需求；指标讨论与核方法选择；目标算法——有限期核 Fitted Q Evaluation；实验结果与讨论；结论。论文论证核方法优势的主线是**稳定性**（区间覆盖无塌缩、偏差对行为策略分布变化鲁棒、不经重要性加权避开权重重尾），辅以性能（RMSE 逐设置占优）与可解释性（Q 曲线特征扰动检验）。

论文继承并如实报告前期工作的事实：前两次作业构建了烘焙鲜品仿真器与日志型 OPE 基准，本作业前一轮的需求估计（NW/LL）主判定为 `not_supported`；冻结 B 日志上的旧 OPE 失败（ESS 约 1.49 / 4.55 / 11.48，满分 480）；第二次作业的 Kernel-DM 是单步直接法，不等同于本文的核 FQE。新一轮工作在修复行为策略 `daily_shock` 泄露并按探索率 $\varepsilon\in\{0.15,0.30,0.50\}$ 重新生成的仿真日志上进行；价值真值为 200 个蒙特卡洛种子的模拟器真值，不是现实门店利润。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 五节结构论文源文件（ctexart，单栏） |
| `main.pdf` | XeLaTeX 编译，单栏，15 页（课程要求不超过 15 页） |
| `figures/fig4_support.png` | 图 1：探索率与动作支持（深折扣占比、ESS 中位、目标概率<0.05 占比） |
| `figures/fig4_estimates_by_eps.png` | 图 2：逐设置平均估计（误差棒为 10 个日志种子标准差） |
| `figures/fig4_ranking.png` | 图 3：策略排序准确率（top-1 与完全一致） |
| `figures/fig4_rmse_by_eps.png` | 图 4：各估计器 RMSE 随探索率变化（对数轴） |
| `figures/fig4_q_curves.png` | 图 5：代表性 SKU 的核 Q 曲线（时段 1/3/5/7，低/高压状态） |
| `figures/fig4_q_sensitivity.png` | 图 6：第 3 时段状态特征影响与第 6 时段贪心动作分布 |
| `figures/fig3_*.png` | 上一轮 NW/LL 论文的图，保留未删，不再被 `main.tex` 引用 |
| `make_figures.py` | 上一轮 NW/LL 论文的图脚本，保留未改 |

图 1--6 由 `scripts/ope_analyze_results.py` 生成；`paper3/revision_notes.md` 记录调整轮次。

## 编译

在 `paper3/` 下运行两次（第二次解析交叉引用）：

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

本机 Git Bash 下 TeX Live 路径为 `/e/texlive/texlive/2025/bin/windows/xelatex.exe`。

## 数据来源

论文中的 OPE 实验数字全部来自 `experiments3/results/ope/` 与 `data/ope_experiments/ope_data_manifest.csv`：

- 模拟器真值：`ground_truth.csv`、`ground_truth_seed_values.csv`
- 验证集选参：`validation_grid.csv`（360 行）、`selected_hyperparams.csv`
- 主结果：`estimates_long.csv`（逐种子）、`metrics_by_setting.csv`、`support_diagnostics.csv`
- 排序：`ranking_by_seed.csv`、`ranking_accuracy.csv`
- 汇总表：`table_main.csv`、`table_by_estimator.csv`、`support_by_eps.csv`、`behavior_action_distribution.csv`
- 可解释性：`q_greedy_by_pressure.csv`、`q_curves_pressure.csv`、`q_partial_dependence.csv`
- 日志清单与 CRN 检查：`data/ope_experiments/ope_data_manifest.csv`、`ope_crn_check.csv`、`ope_experiment_config.json`

报告：`reports3/ope/feasibility_audit.md`（Go/No-Go 审计）、`reports3/ope/protocol.md`（冻结协议）、`reports3/ope/results_analysis.md`（完整结果与分析）、`reports3/ope/change_log.md`（本轮变更）。前期 NW/LL 的数据来源说明仍见 `experiments3/results/` 下既有文件与 `reports3/experiment_analysis.md`。
