# 变更日志：核 Fitted Q Evaluation 调整（assignment3）

## 1. 起点与范围

- 仓库：`aiqidong812/perishable_pricing`，分支 `assignment3`，基线提交 `86f1deb`（删除章节标题中的重复 Section 前缀）。
- 任务：按 `adjustment_prompt.docx` 将第三次作业从“需求预测中的局部线性核回归”扩展为“稀疏价格动作下的动态定价策略价值评估：基于核岭回归的 Fitted Q Evaluation”，同时保持原论文五节行文结构不变。
- 约束执行情况：未修改或删除原始 A/B/C 数据与既有 `experiments3/results/` 下的冻结结果；新数据、结果、报告全部写入独立目录；没有编造结果、指标或文献；未做权重截断；未声称真实门店利润或隐私优势；未将 Kernel-DM 表述为 Kernel FQE；未跳过钩子、未强制推送。

## 2. 新增文件与目录

### 2.1 代码

| 路径 | 说明 |
|---|---|
| `src3/ope/__init__.py` | 包入口 |
| `src3/ope/policies.py` | 目标策略（`fixed_09` / `time_rule` / `dynamic`，均为 $\varepsilon_t=0.10$ 软规则）与行为探索策略、精确动作概率 |
| `src3/ope/simulator.py` | 探索率受控日志生成器（修复 `daily_shock` 泄露；`SeedSequence(seed).spawn(3)` CRN 流）、日志读写、独立回放与蒙特卡洛真值 |
| `src3/ope/features.py` | 13 个可观测状态特征、标准化与 episode 汇总（断言 7-slot 网格完整、无泄露列） |
| `src3/ope/episodes.py` | episode 张量构造与子集筛选 |
| `src3/ope/fqe_engine.py` | 向后 Fitted Q Evaluation 通用引擎 |
| `src3/ope/kernel_fqe.py` | 乘积核 KRR（`NystromKRR`、`ExactKRR`）、核网格配置 |
| `src3/ope/linear_fqe.py` | 同状态/动作/奖励/终止/Bellman 目标下的 Linear FQE（71 维设计向量、相对岭） |
| `src3/ope/ope_metrics.py` | Bias、MAE、RMSE、方差、按日聚类 bootstrap、ESS、排序等指标 |
| `tests/test_ope.py` | 28 项单元测试（账目恒等式、概率重算、Nyström=精确 KRR、玩具 FQE、IPS 单位权重、无泄露、CRN 等） |
| `scripts/ope_generate_data.py` | 生成 30 份探索率受控日志（3 档 $\varepsilon$ × 10 种子）与清单、CRN 检查、配置记录 |
| `scripts/ope_run_experiments.py` | 验证集网格选参（360 个配置）、Kernel/Linear FQE 与 IPS/SNIPS 评估、200 种子模拟器真值、排序与支持诊断 |
| `scripts/ope_analyze_results.py` | 读取冻结结果生成论文表与 6 张图（仅可解释性面板拟合一次选定配置） |

### 2.2 数据（`data/ope_experiments/`，63 个文件，约 11 MB）

- `ope_log_eps{0.15,0.30,0.50}_seed{20250601..20250610}.csv.gz`：30 份日志，每份 20,160 行。
- 每份日志对应的 `.meta.json`（30 个）。
- `ope_data_manifest.csv`、`ope_crn_check.csv`、`ope_experiment_config.json`。

### 2.3 结果（`experiments3/results/ope/`）

- 原始/冻结输出：`ground_truth.csv`、`ground_truth_seed_values.csv`、`validation_grid.csv`（360 行）、`selected_hyperparams.csv`、`estimates_long.csv`、`support_diagnostics.csv`、`metrics_by_setting.csv`、`ranking_by_seed.csv`、`ranking_accuracy.csv`、`experiment_config.json`。
- 分析输出：`support_by_eps.csv`、`behavior_action_distribution.csv`、`table_main.csv`、`table_by_estimator.csv`、`q_greedy_by_pressure.csv`、`q_curves_pressure.csv`、`q_partial_dependence.csv`。
- 运行日志：`experiments3/results/ope_generate.log`、`ope_run.log`、`ope_analyze.log`。

### 2.4 报告（`reports3/ope/`）

- `feasibility_audit.md`：Stage 2 Go/No-Go 报告（`daily_shock` 泄露修复定量影响、7 项机械审计、CRN 验证、无泄露特征）。
- `protocol.md`：冻结的 DGP、估计器、调参、真值、指标、可解释性与隐私边界、环境依赖与复现命令。
- `results_analysis.md`：全部结果表与结论/限制。
- `change_log.md`：本文件。

### 2.5 论文与图

- `paper3/main.tex`（重写，五节结构不变：应用场景与问题需求；指标讨论与核方法选择；目标算法——有限期核 Fitted Q Evaluation；实验结果与讨论；结论）。
- `paper3/main.pdf`（XeLaTeX 编译，单栏，15 页，无未定义引用与 overfull 警告）。
- `paper3/figures/fig4_support.png`、`fig4_estimates_by_eps.png`、`fig4_ranking.png`、`fig4_rmse_by_eps.png`、`fig4_q_curves.png`、`fig4_q_sensitivity.png`（旧 `fig3_*` 未改动，仍保留在目录中）。

## 3. 修改的既有文件

| 路径 | 改动 |
|---|---|
| `paper3/main.tex` | 按调整要求重写为 Kernel FQE 论文；五节标题与角色保持原结构 |
| `paper3/main.pdf` | 重新编译，15 页 |
| `paper3/README.md` | 更新为本次调整后的说明与数据来源 |
| `paper3/revision_notes.md` | 追加“第三轮：按调整要求扩展为 Kernel FQE 评估”一节 |
| `experiments3/README.md` | 追加 OPE 子目录的脚本、结果与复现命令 |
| `README.md` | 更新第三次作业说明，补充 OPE 新目录与复现入口 |

未修改：`data/processed/`、`data/raw/`、`experiments3/results/` 下既有文件（含 `multiseed/`、`version_c/`）、`src3/` 下既有模块、`paper3/figures/fig3_*`、`tests/` 下既有测试。`git status` 在本轮提交前仅显示新增文件与上述 `paper3` 文件。

## 4. 复现

```powershell
py -m unittest tests.test_ope                         # 28 tests
py scripts/ope_generate_data.py                       # 写 data/ope_experiments/
py scripts/ope_run_experiments.py                     # 写 experiments3/results/ope/（约 8 分钟）
py scripts/ope_analyze_results.py                     # 写汇总表、可解释性 CSV 与 paper3/figures/fig4_*.png
cd paper3
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

依赖：Python 3（numpy、pandas、scipy、matplotlib）与 TeX Live 2025（XeLaTeX、ctex）。种子、配置与随机流全部记录在 `data/ope_experiments/ope_experiment_config.json` 与 `experiments3/results/ope/experiment_config.json`。

## 5. 关键结果与限制（详见 `results_analysis.md`）

- 模拟器真值（200 MC 种子）：dynamic 73,403.6 元、time_rule 70,791.9 元、fixed_09 69,287.3 元，MC 标准误约 113 元。
- Kernel FQE 在 9/9 个设置上 RMSE 低于 Linear FQE（低 6%–54%），覆盖率平均 0.97；IPS/SNIPS 明显更差（SNIPS RMSE 为 Kernel 的 2.5–10.6 倍）。
- Kernel FQE 并非无偏（平均偏差为真值的 −3.4% 至 +0.8%，8/9 设置为负）；排序准确率不如 Linear FQE；验证集 Bellman MSE 只在 4/9 设置偏向核；选中的 `h_s=6.0` 位于网格上界；运行时间约为线性/IS 的几十倍。
- 真值均为模拟器真值，不是现实门店利润；数据为仿真数据，不含 PII，不声称隐私优势；Phase 3 的 `not_supported` 与旧日志 OPE 失败保留在论文中。
