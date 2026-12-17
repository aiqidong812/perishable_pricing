# 仿真器真值与核化 OPE 可行性审计

**结论先行：Phase 1 通过（有一条可解释的四舍五入敏感行）；Phase 2 通过；Phase 3 不通过。B 测试期的目标策略几乎没有动作支持，IPS/SNIPS 的估计值可以偏离真值数万元，核化 DM 也没有恢复策略排序。因此，当前数据不支持把核化 OPE 写成论文结论，更不支持“动态策略在真实门店提升利润”的表述。**

本报告只使用仓库已有的 A/B 数据和冻结参数；没有改写 A/B/C 原始生成器，没有重新选带宽或调阈值。C（改变 SAN 成本率、最低毛利约束和时间切分）未入库，故没有做 C 的独立复核。

---

## 1. Phase 1：仿真器审计

### 1.1 代码位置与定义

| 对象 | 定义 | 代码位置 |
|---|---|---|
| 日历、季节、天气、温度、星期因子 | 180 天；天气为共享 Markov 链；季节/星期为校准因子 | `scripts/05_simulate.py:34-68` |
| SKU、价格、成本、保质期、基准需求 | 8 个 SKU；7 档折扣 `1.0…0.4`；成本率、保质期、基准需求为设定值 | `scripts/05_simulate.py:73-98` |
| 初始库存 | `base × store × weekday × season × weather × shelf-window × (1+safety) × production noise`，四舍五入 | `scripts/05_simulate.py:148-156` |
| 状态转移 | 每 2 小时一个 slot；`inventory_start` 为上期 `ending_inventory`；到期库存在 slot 开始时报废 | `scripts/05_simulate.py:158-165`, `215-222` |
| 行为策略 | 由 urgency 与库存压力决定目标折扣，15% 概率在可行动作中均匀探索 | `scripts/05_simulate.py:188-205` |
| 需求 | `NB(mu, k=12)`；`mu = base × day_mult × slot_share × price^(-elasticity) × promo_lift` | `scripts/05_simulate.py:207-214` |
| 奖励 | `revenue - cogs - waste_cost`；最后一期未售出计报废 | `scripts/05_simulate.py:215-222` |
| 行为概率 | `(1-ε)·1[a=nearest] + ε/|feasible|`，再保留 4 位小数 | `scripts/05_simulate.py:204` |
| 需求预测 | 对 `units_sold` 做按 store×SKU×slot 的扩展均值，首日用品类基准填充 | `scripts/05_simulate.py:252-259` |

### 1.2 哪些来自真实数据，哪些是假设

- **来自真实数据校准**：时段需求形状、星期形状、SKU 集中度（法国面包交易日志 234,005 行）；报废率与需求离散度（两店日面板 3,249 行，报废率 13.03%，平均 CV 0.336）。
- **人为假设**：类别价格弹性（面包 1.60、酥点 1.90、三明治 2.20、蛋糕 1.50；SOU 1.75）、12% 促销可见性 lift、NB dispersion=12、日冲击 σ=0.10、生产噪声 σ=0.18、安全库存 12%–38%、最低毛利 15%、各 SKU 保质期与基准需求。它们没有从真实交易中识别，不能当作现实弹性。

### 1.3 账目、库存与概率检查

对 B 日志（20,160 行；16,584 条有效动作；3,576 条无库存行）逐项重算：

- 收入、COGS、报废成本、利润恒等式：全部通过（`profit = revenue - cogs - waste_cost`）。
- 行级库存恒等式：`inventory_start = units_sold + ending_inventory + expired_units`，全部通过；SKU-day 守恒 `produced = sold + waste`，全部通过；slot 间库存衔接全部通过。
- 到期规则：`shelf_life_remaining_h <= 0` 时整批过期，否则 `expired_units=0`，全部通过。
- 动作可行性：所有有效动作均满足 `round(price,1) >= cost×(1+15%)`；概率和恒为 1。
- 概率重算：使用日志中的 `heuristic_action` 重算，16,584 行最大绝对误差 `2.86e-5`（仅来自 4 位小数）；使用日志中 4 位小数的 `daily_shock` 反推 `nearest` 时，**仅 1 行**发生翻转（2024-08-13，S2/SOU/slot 3），日志概率 0.875，按舍入后状态重算为 0.025。该行是舍入敏感，不是抽样机制错误。
- 动作支持：有效动作概率最小 0.0214、最大 0.875；测试期 2,720 条有效动作。

### 1.4 OPE 所需字段与不可部署字段

日志包含状态、动作、奖励、轨迹边界和行为概率，足以做离线评估；但必须区分：

- `demand_mean_latent` 是生成器潜变量，不能作为策略状态。
- `daily_shock` 也是生成器内部量；行为策略本身使用了它，因此行为策略是“日志/ oracle 机制”，不是可直接部署的策略。`action_prob` 条件于包含 `daily_shock` 的完整状态，适合评估该日志机制，但不能据此声称行为策略可部署。
- `demand_forecast` 是对 `units_sold` 的扩展均值，而 `units_sold` 已被库存截断；它不是未截断需求预测。候选人策略若使用它，必须把这一点作为策略输入的限制，而不是“真需求”。
- 无库存行的 `action_prob=1.0`，但 `action_valid=0`；OPE 中必须丢弃或按“无动作”处理，不能把它们当作有效动作。

### 1.5 Phase 1 判定

**通过，附一条舍入敏感行。** 生成器在指定仿真假设下可提供策略价值真值；但该真值只对这个 DGP 成立，不是现实门店利润。

---

## 2. Phase 2：可控策略回放与真值

### 2.1 设计

独立模块 `src3/ope_validation/replay.py` 重实现同一 DGP，策略可插拔：

- **B-conditional**：固定 B 的初始库存、天气和日冲击，仅重抽需求，200 个种子；用于与 B 日志的 OPE 对照。
- **DGP**：同时重抽天气、日冲击、生产噪声和初始库存；用于检查真值对环境分布的敏感性。
- 每个 SKU-slot 预生成一个需求均匀分位数；不同策略共享该分位数和同一 exogenous path，避免策略改变随机数消耗顺序造成错位。
- 每个策略 480 个 SKU-day episode；报告 30 天累计利润、收入、COGS、报废成本、售罄率、损耗率、毛利率；报告 Monte Carlo 均值、标准误、95% CI 和相对行为策略的配对差。
- 策略均为 ε-soft：behavior 0.15；fixed 0.9、time rule、dynamic 均为 0.10。真值对应该随机策略，不是纯确定性规则。

### 2.2 结果（B-conditional，200 seeds）

| 策略 | 30 天利润均值 | 95% CI | 相对 behavior 配对差 | 95% CI |
|---|---:|---:|---:|---:|
| behavior | 68,757 | 68,609–68,905 | — | — |
| fixed 0.9 | 68,258 | 68,132–68,385 | −499 | −565 to −433 |
| time rule | 69,687 | 69,558–69,816 | +930 | +863 to +996 |
| dynamic | 71,560 | 71,435–71,684 | +2,802 | +2,742 to +2,862 |

B 实际测试期利润为 **68,710**，behavior 的 95% CI 覆盖该值；差异来自重抽需求，不是把 B 的历史利润当作反事实。DGP 模式下 behavior 为 70,195（CI 69,977–70,414），dynamic 为 73,292，配对差 +3,096（CI +3,033 to +3,159）；DGP 的 behavior CI 不覆盖 B 的单次实现，符合“B 只是 DGP 的一次抽样”。

经营指标（B-conditional）：

| 策略 | 收入 | COGS | 报废成本 | 损耗率 | 售罄率 | 毛利率 |
|---|---:|---:|---:|---:|---:|---:|
| behavior | 127,695 | 52,007 | 6,931 | 10.5% | 8.9% | 53.8% |
| fixed 0.9 | 127,196 | 51,978 | 6,960 | 11.4% | 9.7% | 53.7% |
| time rule | 128,625 | 52,902 | 6,035 | 9.7% | 10.4% | 54.2% |
| dynamic | 130,497 | 54,130 | 4,807 | 7.2% | 9.8% | 54.8% |

dynamic 的利润改善主要来自少报废、多售出；代价是 COGS 上升、售罄率略升。它是**仿真 DGP 下的候选策略价值**，不是门店实验。

### 2.3 机械校验

- 同一种子重复运行完全一致。
- 同一 seed 下四个策略的 `produced` 相同（共同随机数生效）。
- 对 1 个 seed、2 种模式、4 个策略逐行核对：利润恒等式、行级库存、SKU-day 守恒、slot 衔接、到期规则、售罄标记全部通过（`phase2_replay_checks.json`）。

### 2.4 Phase 2 判定

**通过。** 在指定 DGP 下可以给出带 Monte Carlo 区间的策略价值；该值不是现实因果真值。

---

## 3. Phase 3：OPE 最小基准

### 3.1 评估单位与支持

B 测试期：30 天、480 个 SKU-day、2,720 条有效动作。以 SKU-day 为轨迹单位，IPS/SNIPS/DR 的权重为当天所有有效 slot 的 `π_target(a_t|s_t)/b(a_t|s_t)` 乘积；按日期簇做 500 次 bootstrap。DM 与 Kernel-DM 是“在日志状态分布上”的逐行结果模型插件，不模拟目标策略的库存转移，故只作为朴素基准，不是一致的序列 OPE。

### 3.2 动作支持（核心结果）

| 目标策略 | ESS / 480 | 最大权重 | 规则命中日志动作 | 日志动作目标概率 <0.05 的占比 |
|---|---:|---:|---:|---:|
| behavior | 480.0 (100%) | 1.00 | 87.8% | 12.1% |
| fixed 0.9 | 1.49 (0.31%) | 19.6 | 24.3% | 75.7% |
| time rule | 4.55 (0.95%) | 47.0 | 38.1% | 61.9% |
| dynamic | 11.48 (2.39%) | 48.5 | 54.5% | 45.5% |

行为概率下限为 0.0214；目标策略的大部分日志动作只有 0.014–0.017 的目标概率。也就是说，日志几乎没有覆盖目标策略真正想做的动作；这不是核平滑能修复的缺失支持。

### 3.3 估计值与真值（30 天总额，元）

| 策略 | 真值 | IPS | SNIPS | DM | Kernel-DM | DR |
|---|---:|---:|---:|---:|---:|---:|
| behavior | 68,757 | 68,710 | 68,710 | 71,893 | 68,017 | 68,710 |
| fixed 0.9 | 68,258 | 4,147 | 82,593 | 70,536 | 70,581 | 72,200 |
| time rule | 69,687 | 31,479 | 101,815 | 71,849 | 69,109 | 76,828 |
| dynamic | 71,560 | 32,638 | 67,521 | 71,773 | 68,190 | 66,096 |

### 3.4 误差与排序

- IPS：fixed 的绝对误差约 64,111 元，dynamic 约 38,922 元；4 个策略中只有 2 个的 bootstrap 区间覆盖真值。
- SNIPS：fixed 偏差 +1,669、RMSE 20,595；time 偏差 +27,587、RMSE 32,153；dynamic 偏差 −3,332、RMSE 14,533。区间很宽，fixed 的 95% 区间为 34,625–90,026。
- DM：RMSE 2,850–4,281；Kernel-DM：2,669–4,256；DR：3,437–10,826。DM 的“低误差”来自它在日志状态上直接拟合利润，不是目标轨迹价值；不能据此称其为一个可用的 OPE。
- **策略排序全部失败**。真实排序为 `dynamic > time > behavior > fixed`；IPS 把 behavior 排第一，SNIPS 把 time 排第一、dynamic 最后，DM 把 behavior 排第一，Kernel-DM 把 fixed 排第一，DR 把 time 排第一。Kernel-DM 相对 DM 只在 3/4 个策略上降低 RMSE，dynamic 反而更差，且排序错误；没有稳定的“核方法改善”。

### 3.5 判定

**Phase 3 不通过。** 原因不是核函数形式，而是 B 日志对目标策略的动作支持不足；在没有 overlap 的区域，IPS/SNIPS/DR 的方差和偏差都不可接受，核化结果模型也不能恢复排序。按 issue 的验收规则，停止把核化 OPE 作为论文结论，不强行实现更复杂的核 OPE。

未做“改变探索率/限制动作记录”的受控稀疏实验：baseline 已经没有可用的目标动作支持，重新生成日志会改变行为策略，超出本轮只审计冻结 B 的范围。因此本报告只能否定“在 B 上直接做核化 OPE”，不能推断“在任何稀疏但有 overlap 的日志上核方法都无效”。

---

## 4. 最终结论

1. **仿真器可审计、可回放**：账目、库存、到期、行为概率都通过；一条舍入敏感行需记录。真值是“指定 DGP 下的期望策略价值”，不是门店利润。
2. **B 条件回放可用于真值基准**：behavior 的 95% CI 覆盖 B 的实际利润；dynamic 在仿真中约 +2,802 元/30 天，但这是候选策略在 DGP 中的价值。
3. **OPE 不可行**：目标策略 ESS 仅为 1.5–11.5/480，IPS 固定折扣估成 4,147 元；没有任何估计器恢复 `dynamic > time > behavior > fixed` 的排序。核化 DM 没有稳定改善。
4. **下一步不是换核，而是补支持**：提高行为策略探索率、在目标动作附近采集日志、按日期簇评估、并单独建模库存转移；C 未入库，不能声称独立复核。任何现实门店利润结论都超出当前证据。受控稀疏实验未运行，见 3.5 的边界说明。

---

## 5. 复现

```bash
python -m src3.ope_validation.audit_simulator
python -m src3.ope_validation.replay
python -m src3.ope_validation.validate_replay
python -m src3.ope_validation.ope
python -m src3.ope_validation.make_figures
```

结果目录：`experiments3/results/ope_validation/`。关键文件：`phase1_audit.json`、`phase2_policy_values_b_conditional.csv`、`phase2_seed_values_b_conditional.csv`、`phase2_diagnostics.json`、`phase2_replay_checks.json`、`ope_estimates.csv`、`ope_bootstrap.csv`、`ope_diagnostics.json`、`fig_policy_values.png`、`fig_ope_estimates.png`、`fig_support.png`。
