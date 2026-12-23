> **最终整合说明**：原始模型及冻结结果保持不变；PR #3 的补充脚本与审计分支 `ea86816` 的脚本均保留，输出使用独立文件名。第四次论文图 2 当前引用 `fig_pareto_incremental.png`；策略回放当前引用 `replay_v2.py` 与 `experiments4/results/replay_v2/`，旧 `replay_gam.py` / `gam_replay_results.csv` 保留为历史对照。

# src4：A4 的 GAM 需求模型

本目录只包含第四次作业新增的代码，不修改 A1--A3 的脚本、数据与冻结结果。目标是在同一份校准仿真日志上，比较线性模型、NW/LL 局部核、GAM 与 LightGBM，并把 GAM 的平滑项解释为条件需求曲线，而不是因果弹性。

## 数据与标签

- 主数据：`data/processed/bakery_pricing_log.csv`（A，SHA256 见 `experiments4/results/frozen_config.json`）。
- 外部种子检查：`data/processed/bakery_pricing_log_seed20250601.csv`（B）。
- 主标签：`demand_realized`；辅助标签：`units_sold`。
- 连续特征：`discount_rate`、`inventory_start`、`shelf_life_remaining_h`、`demand_forecast`。
- 类别特征：`sku_id`、`store_id`、`slot_id`、`is_weekend`、`weather`。
- 禁止入模：`demand_mean_latent`、`daily_shock`、`demand_realized`、`units_sold` 等事后量；`data.py` 中有显式禁用集合。
- 时间切分：前 120 天训练、随后 30 天验证、最后 30 天测试；训练/验证/测试分别为 11,061 / 2,725 / 2,705 行。

## 代码结构

| 文件 | 作用 |
|---|---|
| `data.py` | 读取、有效性过滤、时间切分、编码、设计矩阵、数据哈希 |
| `models.py` | `GAMModel`（pyGAM Poisson/LinearGAM）、`LinearModel`、`LGBMModel`、`KernelModel` |
| `protocol.py` | 输出目录、冻结配置、代码哈希、JSON 写出 |
| `selection.py` | 只用验证集选参：GAM `lam`、NW/LL 带宽、LightGBM 两组参数；写 `frozen_config.json` |
| `evaluation.py` | 冻结后一次性测试评价、按日 cluster bootstrap、B 种子外部检查、`units_sold` 辅助、偏效应 |
| `make_figures.py` | 只读冻结 CSV 生成图 1 与图 3，不重新拟合 |
| `make_pareto.py` | 只读冻结 CSV 生成图 2 与表 5、表 6、表 7（前沿、可读性判据、ESS 分档），不重新拟合 |
| `replay_gam.py` | 30 天成本守恒定价回放（表 8）；冻结评价之后追加的事后分析，不参与判定 |
| `replay_v2.py` | 修正版 30 天回放：每策略独立维护历史并滚动更新 `demand_forecast`，支持 50 种子 CRN 配对 |
| `replay_v2_decomposition.py` | 从 `replay_v2_multiseed.csv` 推导 50 种子均值销量/成交收入分解（不重训、不回放） |
| `audit_overdispersion.py` | Pearson φ / 偏差诊断、quasi-Poisson 带与 NB GLM 敏感性 |
| `audit_lambda.py` | 仅验证集的扩展 λ 网格（0.1–10000）与偏效应敏感性 |
| `audit_information.py`、`audit_choice_invariance.py` | 策略特征信息边界与 `choose_action` 对禁止字段不敏感测试 |
| `audit_replay_state.py` | 独立重算滚动预测，核验 23,520 条决策记录状态一致性 |
| `analyze_decisions.py` | 固定状态选择探针、回放预测误差与经营结果分解 |
| `audit_interpretability.py` | 结构清单与校准区间口径审计 |

`make_pareto.py` 与 `replay_gam.py` 都在冻结评价完成之后加入，只读冻结结果或按冻结配置重新拟合，不修改 `frozen_config.json` 与任何 `test_*.csv`。`replay_gam.py` 的模型参数为硬编码（`lam=100`、`n_estimators=201`、`num_leaves=31`），与 `frozen_config.json` 的 `selected` 字段一致，但没有从该文件读取；改动冻结配置后必须同步核对这段代码。

`make_pareto.py` 里的四条可读性判据（`CRITERIA` / `SCORECARD`）是本文为这次比较自定的口径，不是经过验证的可解释性量表：按模型形式判定，每格都记录了支持它的文件或字段，可逐条核对。改动判据就等于改动结论口径，必须同步修改论文表 6 与图 2 面板 (c)。

`code_sha256()` 只覆盖 `data.py` 与 `models.py`（见 `protocol.py` 的 `CODE_FILES`），且对工作区字节求哈希：在 `core.autocrlf=true` 的检出上会得到与冻结值不同的哈希，`evaluation.py` 会因此误报“代码已变”并拒绝运行。冻结值 `570a0795…` 等于把两个文件统一为 LF 后的哈希。若要在换行符设置不同的机器上复现，需先对 `code_sha256()` 做 `\r\n → \n` 归一化；本次提交没有改动该函数，以免影响已冻结的守卫行为。

## 运行

在仓库根目录执行：

```powershell
python -m src4.selection
python -m src4.evaluation
python -m src4.make_figures
python -m src4.make_pareto
```

`selection.py` 只读训练/验证集，测试集不参与选参。`evaluation.py` 在 `frozen_config.json` 的 `test_evaluated=true` 时会拒绝再次读取测试集；只有机械重跑才使用 `--force`，不得用它反复调参。当前配置已经完成一次测试评价，正常复现时应预期该保护触发。`make_figures.py` 与 `make_pareto.py` 不触碰测试集标签以外的数据，也不会写回任何冻结文件，可以重复运行。

依赖见仓库根目录的 `requirements4.txt`（numpy、pandas、scipy、scikit-learn、lightgbm、pygam==0.12.0、matplotlib）。运行环境为 Python 3.12；pyGAM 0.12.0 需要 numpy>=2.0、scipy>=1.16 的版本组合，不要退回 0.9.x。

## 输出

所有结果写入 `experiments4/results/`。关键文件：

- `frozen_config.json`：数据哈希、切分、选参网格、最终配置、代码哈希。
- `selection_candidates.csv`：验证集全部候选与耗时。
- `test_metrics.csv`、`test_by_discount.csv`、`test_predictions.csv`：一次性测试评价。
- `bootstrap_deltas.csv`：GAM 相对各基准的按日 cluster bootstrap。
- `external_B_metrics.csv`：A 训练、B 测试的外部种子检查。
- `units_sold_metrics.csv`：辅助标签检查。
- `partial_effects.csv`、`gam_summary.json`：GAM 平滑项、EDF、AIC 与偏效应。
- `pareto_metrics.csv`、`pareto_frontier.csv`：各模型自身指标的按日聚类区间、复杂度当量、可读性记分与五组目标下的非支配集（事后）。
- `interpretability_scorecard.csv`：四条可读性判据 × 五个模型的判定结果与依据（事后）。
- `ess_by_discount.csv`：NW/LL 在测试集各折扣档的 ESS 与最大权重（事后）。
- `gam_replay_results.csv`：30 天成本守恒定价回放（事后，不参与判定）。
- `replay_v2/`：修正滚动预测后的 seed=7 对照与 50 种子配对回放；`replay_v2_summary.csv` 与 `replay_v2_pairwise.csv` 为论文表 8 及正文数字来源。
- `audit/`：过度离散、NB GLM、λ 扩展网格、信息边界、误差—决策分析与记分卡审计输出。

完整字段说明见 `experiments4/results/README.md`。
