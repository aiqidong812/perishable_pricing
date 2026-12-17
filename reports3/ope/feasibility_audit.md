# OPE 可行性审计报告（Stage 2）

**结论：Go。** 新的探索率受控日志 `data/ope_experiments/` 通过六项审计——episode 边界与 7-slot 网格完整、库存/奖励恒等式无违反、动作可行性与概率重算精确一致、行为策略不再读取当日需求冲击 `daily_shock`、探索动作的概率由精确公式给出、不同探索率日志在共同随机数（CRN）下共享环境与需求分位数。原有 A/B/C 数据集与 `experiments3/results/ope_validation/` 旧结果未做任何修改。

本报告对应调整要求 Stage 2，所引用的全部数字可由 `tests/test_ope.py`（28 项单元测试全部通过）与 `scripts/ope_generate_data.py` 内置检查复现。

---

## 1. 前期事实的继承

Phase 1–3 的审计结论（`reports3/simulator_ope_feasibility_audit.md`）原样继承：仿真器账目可审计；冻结的 B 日志对目标策略几乎无动作支持（`fixed_09` ESS≈1.49、`time_rule`≈4.55、`dynamic`≈11.48，满分 480），IPS/SNIPS/DR 无法恢复策略排序，Kernel-DM 排名失败。本轮不再使用 B 日志做估计，而是在同一 DGP 上重新生成"探索率受控"的日志，检验核方法在**有理论 overlap 保证**时的表现。Phase 3 的失败未被隐藏。

## 2. 修复的问题：行为策略对 `daily_shock` 的依赖

旧生成器 `scripts/05_simulate.py` 的行为规则在 `expected_rest` 中乘以 `daily_shock`，而 `daily_shock` 是当天不可观测的需求冲击。这使行为策略成为"oracle 机制"：策略条件于日志里不存在的状态变量，OPE 无法以可观测状态复现行为概率。

新生成器 `src3/ope/simulator.py` 的改动：

- `daily_shock` 只乘入实现需求的 `day_mult`，用于生成 `demand_realized`；
- 行为规则的 `expected_rest = base × store_f × dow_factor × season_factor × weather_factor × Σ_{τ≥t} slot_share[τ]`，全部为定价时可观测变量（`src3/ope/policies.py: expected_rest_observable`）；
- `daily_shock` 仍写入日志，但仅作审计列，不进入任何策略输入或状态特征（`tests/test_ope.py::TestSimulatorAndPolicies::test_daily_shock_not_policy_input` 以两行同一切面特征、仅 `daily_shock` 不同的记录断言规则输出相同）。

定量影响（`eps=0.15, seed=20250601`，16,471 条有效动作）：

| 指标 | 数值 |
|---|---:|
| 旧规则（含 daily_shock）与新规则选择不同动作的行占比 | 4.10% |
| 日志动作命中新规则（含探索碰巧同动作） | 87.38% |
| 探索标记与 `daily_shock` 的相关系数 | 0.0057 |

即约 4% 的有效决策行确实受泄露影响；修正后探索与否同不可观测冲击无关。

## 3. 探索率受控的行为策略

每个有效行按 `π(a|s) = (1−ε)·1[a=a*(s)] + ε/|A(s)|` 抽样，`A(s)` 为满足 `round(list_price·discount, 1) ≥ cost·(1+0.15)` 的折扣档；`action_prob` 由同一公式精确写入（不再四舍五入到 4 位小数）。`ε ∈ {0.15, 0.30, 0.50}`，每个 ε 各生成 10 个种子（20250601–20250610）× 2 门店 × 8 SKU × 180 天。测试期的三个目标策略 `fixed_09`、`time_rule`、`dynamic` 定义与 Phase 2 回放完全一致并同为 ε=0.10 ε-soft，定义不含任何日志相关量（`dynamic` 的 `expected_rest` 同为可观测版本）；改变探索率只改变行为日志，不改变目标策略。

### 3.1 日志清单与检查（30 份日志均值）

| ε | 行数 | 有效行 | 训练/验证/测试有效行 | 动作格覆盖率(train+val) | 折扣 0.4 占比 | 折扣 0.5 占比 | 折扣 0.6 占比 | 平均行为概率 | 报废件数 | 产量 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | 20,160 | 16,453 | 10,977 / 2,743 / 2,734 | 0.9291 | 1.07% | 2.95% | 4.26% | 0.765 | 10,875 | 101,866 |
| 0.30 | 20,160 | 15,310 | 10,206 / 2,563 / 2,541 | 0.9313 | 2.09% | 5.03% | 6.10% | 0.570 | 8,234 | 101,866 |
| 0.50 | 20,160 | 13,843 | 9,210 / 2,323 / 2,309 | 0.9313 | 3.53% | 7.97% | 8.58% | 0.366 | 5,498 | 101,866 |

要点：初始库存与天气、需求分位数在不同 ε 间完全相同（CRN），因此产量均值一致；ε 越大，行为策略越常探索深度折扣，深折扣档占比成倍上升，有效行随售罄增多而减少。粗粒度的"格子覆盖率"在三个 ε 下已接近饱和（约 0.93），因此论文中把支持度证据放在**各折扣档占比、行为概率下限、目标策略规则动作在日志中的出现率、IPS 权重 ESS** 上，而不是仅用格子覆盖率。逐日志数值见 `data/ope_experiments/ope_data_manifest.csv`。

## 4. 七项机械审计（全部通过）

对所有 30 份日志运行 `scripts/ope_generate_data.py::_checks`：

| 检查 | 结果 |
|---|---|
| 动作概率重算最大绝对误差（精确公式） | 0.0（全部 30 份） |
| 行级库存恒等式 `inventory_start = sold + ending + expired` 违反数 | 0 |
| Slot 间衔接 `inventory_start(t+1) = ending(t)` 违反数 | 0（含无效行） |
| 奖励恒等式 `profit = revenue − cogs − waste_cost` 最大误差 | ≤ 1e-12 元（CSV 保留 2 位小数） |
| 日志 `feasible_mask` 与按价格/成本重算一致 | 30/30 为真 |
| 7-slot 网格完整性（每个 SKU-day 恰 7 行、slot 1..7） | 单元测试与 `features.add_state_features` 断言共同保证 |
| 终止与报废：slot 7 结束时未售出计报废；`shelf_life_remaining_h ≤ 0` 的行 `action_valid=0`、整批计报废、`action_prob=1` | 测试 `test_dead_state_analytic_value` 与仿真器会计测试通过 |

Episode 定义：每个 SKU-day 为一条长度 7 的轨迹，日初库存独立重置；`γ=1`，终期（slot 7）奖励已扣除清货报废成本，因此轨迹利润之和等于 SKU-day 总利润。

## 5. 共同随机数（CRN）验证

`np.random.SeedSequence(seed).spawn(3)` 分别生成环境流（天气、温度、门店-日冲击、生产噪声与安全系数）、需求分位数流、行为均匀数流，且需求与行为均匀数预先整块生成，不随 ε 改变消耗顺序。`data/ope_experiments/ope_crn_check.csv` 对每个种子比较 ε 两两组合：slot 1 库存、天气、温度、`daily_shock`、可行掩码完全一致（30 对全部为 True）；`eps 0.15→0.30` 动作改变行占比约 17%–18%，`0.15→0.50` 约 36%–37%。有效掩码在不同 ε 间可因售罄路径不同而不同，这是 CRN 下的预期行为。

## 6. 状态特征无泄露

`src3/ope/features.py` 的 13 个状态特征只由日志中定价时可得的量与当日售前信息构成：`log_available`、`shelf_life_remaining_h`、`urgency`、`log_forecast`、`log_forecast_rest`、`log_inv_pressure`、`log_sku_cum_ratio`、`log_store_cum_ratio`、`obs_mult`、`base_daily_demand`、`list_price`、`unit_cost`、`temperature_c`。`demand_realized`、`units_sold` 的当日值、`daily_shock`、`waste_cost`、`profit` 均不进入状态；SKU 以类别编码进入核与线性设计矩阵。单元测试 `TestFeatures` 断言特征列中不存在泄露字段、累计比率按 episode 因果计算、无 NaN。

## 7. Go / No-Go 判定

| 条件 | 状态 |
|---|---|
| 行为策略只依赖可观测状态，概率精确 | 通过（最大重算误差 0.0） |
| 三档 ε 日志覆盖目标策略动作（行为概率有正下界，ε/|A|） | 通过（理论与实测一致） |
| 账目、库存、到期、终止正确 | 通过 |
| CRN 跨 ε 成立 | 通过 |
| 状态特征无未来信息 | 通过 |
| 原始 A/B/C 数据与旧结果未改动 | 通过（`git status` 仅新增文件） |

**判定：Go。** 可以进入 Kernel FQE / Linear FQE / IPS / SNIPS 实验与真值对比。

## 8. 复现

```bash
py -m unittest tests.test_ope
py scripts/ope_generate_data.py            # 写 data/ope_experiments/
py scripts/ope_run_experiments.py          # 写 experiments3/results/ope/
py scripts/ope_analyze_results.py          # 汇总表与图
```
