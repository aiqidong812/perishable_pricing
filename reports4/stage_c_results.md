# Assignment 4 阶段 C 结果报告

## 0. 范围与状态

- 工作分支：`assignment4-audit`，从远端 `assignment4` 的 `d3828e1` 建立。
- 本阶段完成 B1–B7；B8 只保留设计，未实施完整动态规划。
- 未修改 `paper4/main.tex`，未修改原始数据，未覆盖任何冻结结果。
- 新增输出：`experiments4/results/audit/` 与 `experiments4/results/replay_v2/`。
- 独立环境：工作区 `.venv-audit`（`--system-site-packages`），`statsmodels 0.15.0`；版本见 `experiments4/results/audit/environment.txt`。
- 阶段 C 完成时分支尚未合并；最终整合已于 2026-12-23 并入 `assignment4`（见最终提交与 `paper4/main.tex`）。

## 1. 复现命令

在 `_push2` 目录下：

```powershell
..\.venv-audit\Scripts\python.exe -m src4.audit_information
..\.venv-audit\Scripts\python.exe -m src4.audit_choice_invariance
..\.venv-audit\Scripts\python.exe -m src4.audit_overdispersion
..\.venv-audit\Scripts\python.exe -m src4.audit_lambda
..\.venv-audit\Scripts\python.exe -m src4.replay_v2 --seeds 7 --tag seed7
..\.venv-audit\Scripts\python.exe -m src4.audit_replay_state
..\.venv-audit\Scripts\python.exe -m src4.replay_v2 --seeds 1-50 --tag multiseed50
..\.venv-audit\Scripts\python.exe -m src4.analyze_decisions
..\.venv-audit\Scripts\python.exe -m src4.audit_interpretability
```

环境记录：

```powershell
..\.venv-audit\Scripts\python.exe -m pip freeze | Set-Content -Encoding UTF8 experiments4\results\audit\environment.txt
```

## 2. 新增文件

代码：

- `src4/audit_overdispersion.py`：B1 诊断、quasi-Poisson、NB GLM（spline 与 linear 两个敏感性）。
- `src4/audit_lambda.py`：B2 扩展 λ 网格，仅验证集。
- `src4/audit_information.py`：B5 特征/信息边界断言。
- `src4/audit_choice_invariance.py`：B5 `choose_action` 对 oracle/outcome 字段不敏感测试。
- `src4/replay_v2.py`：B3/B4 状态一致滚动预测回放、50 种子 CRN。
- `src4/audit_replay_state.py`：B3 预测历史状态核验。
- `src4/analyze_decisions.py`：B6 误差—决策—经营指标分析。
- `src4/audit_interpretability.py`：B7 记分卡口径审计。

结果目录：

- `experiments4/results/audit/`：诊断、quasi 带、λ 网格、信息边界、误差与决策分析、记分卡 v2。
- `experiments4/results/replay_v2/`：seed=7 对照、50 种子回放、排名稳定性、极端种子、配置与状态核验。

未修改的原有文件：`src4/replay_gam.py`、`src4/data.py`、`src4/models.py`、`src4/selection.py`、`src4/evaluation.py`、`experiments4/results/*`、`paper4/main.tex`。

## 3. 测试与核验

| 检查 | 结果 | 证据 |
|---|---|---|
| 策略特征不含 oracle/outcome | PASS | `audit/information_audit.json`；`FORBIDDEN` 交集为空 |
| 扰动 latent/outcome 后特征不变 | PASS | 特征矩阵逐元素相等 |
| 扰动 oracle 字段后 `choose_action` 不变 | PASS | `audit/choice_invariance.json`，60/60 |
| 滚动预测只用本策略前日销量 | PASS | `replay_v2/forecast_state_check.json`：23,520 行，最大误差 0.0 |
| 首日预测与原始初始化一致 | PASS | 首日最大误差 0.0 |
| 成本守恒 | PASS | `replay_v2_single.csv` 全部 `implied_cost≈57434.38`，最大偏差 0.02 < 0.25 |
| 50 种子完整性 | PASS | `replay_v2_multiseed.csv` 350 行 = 50×7，无缺失 |
| 多种子汇总无缺失 | PASS | `replay_v2_summary.csv` 7 行，18 列无 NaN |
| 预测状态与策略历史一致 | PASS | 见 `forecast_state_check.csv` |

## 4. B1：过度离散与替代分布

### 4.1 诊断

| 范围 | n | Pearson φ | 偏差/df |
|---|---:|---:|---:|
| 全部有效行 | 16,491 | **1.506** | **1.575** |
| 测试集有效行 | 2,705 | **1.445** | 1.516 |
| 4 折 | 180 | **3.511** | 3.610 |
| 5 折 | 527 | 2.599 | 2.639 |
| 6 折 | 714 | 2.001 | 2.026 |
| 7 折 | 920 | 1.591 | 1.650 |
| 8 折 | 1,532 | 1.522 | 1.584 |
| 9 折 | 3,975 | 1.350 | 1.445 |
| 1.0 折 | 8,643 | 1.419 | 1.482 |

- GAM 训练残差偏差/df = **1.678**；GAM 测试拟合后 φ = 1.471；LightGBM 测试 φ = 1.753。
- 4 折 φ 明显最高，说明过度离散在深折最严重。

### 4.2 quasi-Poisson 校正

- 以链接尺度标准误乘 `sqrt(φ)` 的近似方式校正已有逐点带：
  - 4 折带宽度比 **1.874**；
  - 5 折 1.612，6 折 1.415，7 折 1.262，8 折 1.234，9 折 1.162，1.0 折 1.191；
  - 库存、保质期、预测、SKU、时段、门店、周末、天气均约 **1.228**。
- 结论：整体区间约窄 1.23 倍，4 折约窄 1.87 倍；论文中“95% 带”必须改为“Poisson 模型型/描述性带”，4 折尤其不能当作精确区间。
- 点预测、MAE/RMSE/R² 和按日 bootstrap 不受影响；原主结论“GAM 没有显著优于 LightGBM”不需要因过度离散改变。

### 4.3 NB 对照

| 模型 | 验证 MAE | 验证 RMSE | 测试 MAE | 测试 RMSE | 测试 R² |
|---|---:|---:|---:|---:|---:|
| GAM-Poisson（冻结） | 2.4275 | 3.5702 | **2.2828** | **3.3318** | **0.7001** |
| LightGBM（冻结） | 2.4071 | 3.6876 | 2.2790 | 3.5615 | 0.6573 |
| NB GLM（spline，α=1/12） | 2.5897 | 4.2137 | 2.5174 | 4.4037 | 0.4761 |
| NB GLM（linear，α=1/12） | 2.4900 | 3.6882 | 2.3855 | 3.5217 | 0.6649 |

- NB GLM 使用生成机制一致的 α=1/12，是**环境真值敏感性**，不是可部署的模型选择。
- 两种 NB GLM 都没有超过 Poisson GAM；spline 版还出现不稳定/过拟合。**没有数据依据替换冻结的 Poisson GAM**。
- pyGAM 0.12 没有 NegativeBinomialGAM；上述 NB GLM 不是 NB GAM。

## 5. B2：λ 扩展网格（仅验证集）

| λ | 验证 MAE | 验证 RMSE | EDF | 4 折 MAE |
|---:|---:|---:|---:|---:|
| 100 | 2.4275 | 3.5702 | 31.69 | 9.4266 |
| 300 | **2.4262** | **3.5669** | 28.44 | 9.1444 |
| 1000 | 2.4282 | 3.5750 | 24.40 | **8.8491** |
| 3000 | 2.4409 | 3.6002 | 20.12 | 8.8177 |
| 10000 | 2.4836 | 3.6650 | 14.76 | 9.1397 |

- λ=300 的总体验证 MAE 最低；λ=1000 的 4 折更好，但验证总 MAE 略高于 λ=300、低于 λ=100。
- **λ=100 不是内部最优，也不是搜索边界**；“λ=100 最优”应改为“原网格内最优；扩展网格显示 300/1000 可进一步降低 EDF，预测差异很小”。
- 偏效应稳定性：
  - 折扣曲线 λ=100→300 最大相对变化约 1.3%，→1000 约 3.0%；曲线形态稳定。
  - 库存 5.8%/15.8%，保质期 13.3%/29.8%，`demand_forecast` 34.9%/103.7%；预测项的尾部偏效应对 λ 敏感。
- 本轮未用测试集选 λ，也没有把主模型静默改为 λ=300/1000。若阶段 D 要改主模型，应先在外部 B 做一次独立评价，或只作为验证集敏感性报告。

## 6. B3：滚动预测修正与 seed=7 对照

机制：

- 每个策略独立维护 `history[(store, sku, slot)]`；
- 初始化用测试期之前的 `units_sold`（train+val）；
- 第 t 天预测 = 该策略前日模拟销量的扩展均值；当天销量在当天结束后才追加；
- 所有策略使用相同初始化、候选动作、模型和 CRN；
- 策略特征不含 `demand_mean_latent`/`demand_realized`；`mu_for` 只在环境生成器中使用 latent。

seed=7 对照：

| 策略 | 旧利润 | 新利润 | 新−旧 |
|---|---:|---:|---:|
| tiered_rule | 71,353.4 | 71,353.4 | +0.02 |
| guardrail_gam | 71,037.2 | 71,030.0 | −7.18 |
| status_quo | 69,559.6 | 69,559.6 | +0.02 |
| guardrail_lgbm | 69,168.7 | 69,207.8 | +39.12 |
| logged | 67,118.9 | 67,118.9 | +0.02 |
| myopic_lgbm | 64,213.7 | 64,452.4 | +238.72 |
| myopic_gam | 60,750.0 | 60,750.0 | +0.02 |

- 状态核验通过：23,520 条决策记录的 `forecast` 与自身历史重算值完全一致。
- 修正后 seed=7 的 `guardrail_gam − guardrail_lgbm` 从 1,868.5 元变为 **1,822.2 元**；方向不变。
- 规则类策略几乎不变，变化集中在模型策略；说明该 seed 下预测反馈对结论影响有限，但不能据此忽略机制问题。

## 7. B4：50 种子 CRN 配对回放

### 7.1 利润与经营指标

| 策略 | 利润均值 | 95% CI | 报废率 | 销量 | 缺货量 | 排名第 1 |
|---|---:|---:|---:|---:|---:|---:|
| tiered_rule | **70,866.2** | [70,573.4, 71,159.1] | 16.30% | 12,722.7 | 293.8 | 50/50 |
| guardrail_gam | 70,467.8 | [70,162.8, 70,772.7] | 16.85% | 12,639.4 | 284.7 | 0/50 |
| status_quo | 69,285.1 | [68,977.6, 69,592.6] | 19.26% | 12,273.3 | 321.7 | 0/50 |
| guardrail_lgbm | 68,670.3 | [68,362.1, 68,978.4] | 20.57% | 12,073.7 | 235.6 | 0/50 |
| logged | 67,398.5 | [67,144.0, 67,653.1] | 11.07% | 13,518.8 | 1,022.7 | 0/50 |
| myopic_lgbm | 64,061.9 | [63,811.2, 64,312.6] | 8.19% | 13,955.8 | 711.4 | 0/50 |
| myopic_gam | 60,743.7 | [60,555.5, 60,931.9] | 4.38% | 14,534.7 | 901.6 | 0/50 |

### 7.2 关键配对差值（50 个种子配对）

| 对比 | 均值差 | 95% CI | 胜率 |
|---|---:|---:|---:|
| tiered_rule − guardrail_gam | +398.5 | [365.0, 431.9] | 1.00 |
| tiered_rule − guardrail_lgbm | +2,196.0 | [2,155.8, 2,236.2] | 1.00 |
| guardrail_gam − status_quo | +1,182.7 | [1,145.0, 1,220.3] | 1.00 |
| guardrail_gam − guardrail_lgbm | **+1,797.5** | **[1,753.6, 1,841.4]** | **1.00** |
| guardrail_lgbm − status_quo | −614.9 | [−660.1, −569.6] | 0.00 |
| logged − status_quo | −1,886.6 | [−2,036.6, −1,736.6] | 0.00 |
| myopic_gam − status_quo | −8,541.4 | [−8,734.3, −8,348.6] | 0.00 |
| myopic_lgbm − status_quo | −5,223.2 | [−5,407.1, −5,039.3] | 0.00 |

### 7.3 排名稳定性与极端种子

- `tiered_rule` 50/50 第 1；`guardrail_gam` 50/50 第 2；`status_quo` 50/50 第 3。
- `guardrail_lgbm` 49/50 第 4（1 次第 5）；`logged` 49/50 第 5（1 次第 4）。
- `myopic_lgbm` 50/50 第 6；`myopic_gam` 50/50 第 7。
- 极端种子：主策略的最低利润集中在 seed=45，最高在 seed=47；最差日多为 2024-08-07 或 2024-07-30。剔除 seed 45/47 后，`guardrail_gam − guardrail_lgbm` 为 +1,803.1（95% CI [1,758.2, 1,848.0]），方向不变。
- **事实判断**：在修正后的 50 种子仿真回放中，护栏 GAM 稳定优于护栏 LightGBM，且优于现状；但 `tiered_rule` 仍最高，且所有结果均为固定模型/固定策略形式/单一仿真器的探索性证据。

## 8. B5：信息边界

- 策略特征列：9 个，均不含 `FORBIDDEN`；把 latent/realized/units_sold/lost_sales/daily_shock 全部改动后特征矩阵不变。
- `choose_action` 60 次扰动测试全部相同。
- `demand_mean_latent` 只进入 `mu_for` 环境生成；`factor` fallback 也只用于环境。
- `demand_forecast` 是决策前可得的 observable；修正后来自策略自身前日销量，不是当天/未来，也不是 latent。

## 9. B6：误差到决策与经营指标

### 9.1 误差分布（现有测试集）

| 模型 | MAE | RMSE | p99 绝对误差 | max 绝对误差 | >10 件 |
|---|---:|---:|---:|---:|---:|
| GAM | 2.2828 | 3.3318 | 11.719 | 38.628 | 41 |
| LightGBM | 2.2790 | 3.5615 | 12.599 | 61.313 | 46 |

- 分档：0.4 折 RMSE GAM 10.898 vs LightGBM 14.461；0.6 折 4.555 vs 5.449；0.5 折 GAM 6.504 vs 6.054。RMSE/R² 优势来自深折尾部，不是所有档位都更好。

### 9.2 固定状态模型选择探针

- 2,705 个有效状态中，GAM 与 LightGBM 的折扣选择分歧率 **85.1%**（2,301/2,705）；平均绝对折扣差 0.160（分歧状态下 0.188）。
- 模型隐含单期毛利差平均 +1.14 元/状态（GAM 更高）；这只说明在同一状态下 GAM 倾向选择略不同的折扣，不是实际利润。
- 分时段分歧率 68.9%–90.0%，第 7 时段最低，第 1–2 时段最高。

### 9.3 seed=7 经营分解（仅描述）

- `guardrail_gam` vs `guardrail_lgbm`：利润 +1,822.2；收入 +1,822.2；COGS +1,812.3；报废成本 −1,812.3；销量 +584；报废 −584；缺货 +68；平均折扣 −0.03。
- 由于总成本守恒，利润差几乎等于收入差；GAM 多卖了 584 件、少报废 584 件，代价是多缺货 68 件。
- 回放中的预测误差：`guardrail_gam` MAE 1.921，`guardrail_lgbm` MAE 1.707；`myopic_gam` 2.821，`myopic_lgbm` 2.548。**GAM 的回放误差并不更低，利润优势不能写成“预测更准”**；它来自同状态下的折扣选择及销量/报废/缺货路径。

## 10. B7：解释性记分卡审计

- 结构分仍是 GAM 4/4、OLS 4/4、NW/LL/LightGBM 0/4；这是本研究自定义的 native 形式清单，不是通用量表。
- 校准区间分全部为 0：GAM 的带是固定基准比值带、未校正过度离散；OLS 的系数区间本次未导出。
- 0/4 只表示冻结流程没有导出原生逐变量效应，不表示 LightGBM/NW/LL 不可解释；SHAP/PDP 可事后解释，但不在冻结流程内。

## 11. 对论文结论的建议（阶段 D 用）

**可以保留：**

- GAM 总体 MAE 与 LightGBM 不可区分；相对 OLS/NW/LL 更好。
- GAM 的 RMSE/R² 更好，但主要来自 0.4/0.6 折尾部，不是全面占优。
- 偏效应是条件关联，不是因果弹性；库存偏效应很弱；折扣曲线在 4–6 折最陡。
- GAM 提供结构化的逐变量曲线与 EDF；但 4/4 是自定义清单。

**需要调整/降级：**

- “λ=100 最优”改为“原网格内最优；扩展网格 λ=300 验证 MAE 略低、λ=1000 EDF 更低；未用测试集重选”。
- “95% 逐点带”改为“Poisson 模型型/描述性带”；4 折带宽约窄 1.87 倍；quasi-Poisson 校正结果单列。
- “GAM 是唯一两项都不落后的模型”加“在本研究自定义 native 可读性清单上”。
- “30 天回放进一步证实”改为：“修正滚动预测后的 50 种子仿真回放中，护栏 GAM 平均比护栏 LGBM 高 1,797.5 元（95% CI 1,753.6–1,841.4）；但 tiered_rule 仍最高，且属于事后、单仿真器的探索性证据，不能外推为真实门店因果效果。”
- 删除“排序发生逆转，说明 LightGBM 系统性低估”的因果措辞；改为描述性结果 + 机制限制。
- 补充“当前 guardrail/myopic 是单期启发式，非动态最优；B8 一步前瞻仅设计未实施”。

**不能保留：**

- 任何把 GAM 回放利润优势写成“预测更准导致”的表述；B6 显示回放 MAE 反而是 LGBM 更低。
- 任何把 0/4 写成 LightGBM 不可解释的表述。

## 12. 尚未解决问题

1. 阶段 D 论文尚未修改；需要根据上述结果更新摘要、2.3/4.4/4.5/4.7/结论与表 8。
2. λ=300/1000 只是验证集敏感性；没有在外部 B 上评价，也没有改冻结测试主模型。是否改主模型需单独确认。
3. NB GLM 只是敏感性（且用生成机制 α=1/12）；没有实现 NB GAM（pyGAM 不支持）。
4. B8 一步前瞻库存价值只设计未实施；当前策略仍不是动态最优。
5. 回放是固定模型、固定策略形式、单一仿真器；50 种子只量化需求随机性，不覆盖模型/仿真器结构不确定性。
6. 回放收益差主要来自收入/销量/报废路径，未做真实门店验证或因果识别。
7. 阶段 C 完成时分支 `assignment4-audit` 尚未合并；最终整合提交已将成果并入 `assignment4`，阶段 C 原文保留作审计记录。

## 13. 结论摘要

- **过度离散**：存在，整体 φ≈1.5、4 折 3.5；点预测结论可保留，区间/显著性降级。
- **λ**：λ=100 不是内部最优；λ=300 验证 MAE 略低，λ=1000 EDF 更低但总 MAE 略高；未用测试集重选。
- **滚动预测**：已修正并通过 23,520 行状态核验；seed=7 结果与旧结果接近，但机制现在一致。
- **多种子**：tiered_rule 仍第 1；guardrail_gam 稳定第 2、guardrail_lgbm 第 4；GAM 护栏配对差值 +1,797.5 元，区间不含 0；但属仿真探索性证据。
- **误差到经营**：GAM 的测试 RMSE 优势来自深折尾部；回放 MAE 并不更低，利润差不能归因于“预测更准”。
- **解释性**：结构可读性与校准区间必须分开；0/4 不等于不可解释。
