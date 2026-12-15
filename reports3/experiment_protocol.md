# 第三次作业实验协议（Experiment Protocol）

版本：v1（2026-12-14），阶段 4 开始前冻结；阶段 4 完成后仅作状态注记。
适用分支：`assignment3`。B 已生成、模型已训练、B 测试集已一次性评价；本协议保留为阶段 4 的执行记录，实际结果见 `reports3/experiment_analysis.md` 与 `experiments3/results/decision.json`。

状态注记（2026-12-15）：本轮优化未修改本协议、冻结配置、阈值或 `decision.json` 主判定。新增的同带宽 / A/B 双种子对照（`experiments3/scripts/14_same_bandwidth_ab.py`）属于探索性归因补充，不参与预注册判定；置换检验修正置换列、代码哈希字段定位、bootstrap 非负比例措辞均记录于 `reports3/deviations.md` D10--D12。第二轮合并的十种子复核（`20_multiseed.py`、`21_fixed_bandwidth.py`）属事后探索、版本 C（`22_c_acceptance_gates.py`、`--version C`）为独立预注册复制，两者的配置、结果与判定分别存放在 `experiments3/results/multiseed/` 与 `results/version_c/`，均不改写本协议或 B 的 `decision.json`；见 D13--D15。

## 1. 目的与边界

- 目的：在独立确认数据上检验“深折边界局部线性核（LL）相对固定带宽 NW 的边界偏差修正与稳定性”。
- 不做：不把定价回放作为正式实验；不要求整体 MAE 超过 GBM；不在测试集上调 h/λ/阈值。
- 旧成果：`paper2/`、`src2/`、`experiments2/` 只读，不修改；`src3/` 的 NW 基线注明来源。

## 2. 数据版本与访问规则

| 版本 | 文件 | 种子 | 用途 | 访问状态 |
|---|---|---|---|---|
| A 开发 | `data/processed/bakery_pricing_log.csv` | 20240301 | 探索、训练、验证 | 已使用 |
| B 确证 | `data/processed/bakery_pricing_log_seed20250601.csv` | 20250601 | 正式训练/验证/测试 | 已生成并通过十项校验；测试已一次性评价 |
| C 回退 | A 的训练+验证 | — | 嵌套 CV | 备选 |

**测试集访问日志**（每次打开必须记录；最终随代码提交）：

| 日期 | 版本 | 用途 | 是否查看结果 | 是否用于调参 |
|---|---|---|---|---|
| 2026-12-14 | A | 阶段 2 探索性试点 | 是 | 是（仅探索） |
| 2026-12-14 | B | 正式最终评价 | 一次 | 否 |

规则：

1. B 的测试集在 h、λ、阈值、代码全部冻结前不得读取标签或计算指标。
2. 只允许在 B 验证集上选择 h；B 测试集只跑一次。
3. 若发现代码 bug 必须重跑测试，记录原因、时间与影响；不能静默覆盖旧结果。
4. A 的测试结果只作 exploratory，不进入确证表格。

## 3. 阶段 P0：冻结与清点

- 记录 A 的 SHA256、行数、列数、有效行数、切分计数。
- 记录本协议文件的 SHA256。
- 确认 `main`/`assignment3` 起点、`assignment2_review` tip；写入 `experiments3/results/protocol_manifest.json`。
- 确认旧目录未被修改：`git status` 只能出现 `src3/`、`experiments3/`、`paper3/`、`reports3/`。

## 4. 阶段 P1：生成确认数据 B

### 4.1 生成

1. 复制 `scripts/05_simulate.py` → `src3/simulate_replication.py`。
2. 只改四处：`RNG_SEED = 20250601`；`OUT_CSV` 改为 `data/processed/bakery_pricing_log_seed20250601.csv`；`OUT_PARAMS` 与 `OUT_SUMMARY` 改为 `experiments3/results/sim_params_seed20250601.json`、`experiments3/results/sim_summary_seed20250601.json`。
3. 用 `git diff --no-index` 保存原文件与副本的差异，写入 `reports3/replication_sim_diff.md`；除上述四处外必须无差异。
4. 运行一次，记录运行时间、Python/NumPy 版本、命令。

### 4.2 校验（全部通过才进入 P2）

| 检查 | 期望 |
|---|---|
| 行数 × 列数 | 20,160 × 38 |
| 主键重复 | 0 |
| 缺失单元格 | 0 |
| 每店-SKU-日组行数 | 7 |
| `action_valid==1` | 约 16,491（允许随机波动，记录实际值） |
| 账实差：上架−售出−报废 | 0 |
| 切分计数 | 13,440 / 3,360 / 3,360 |
| 日期范围 | 与 A 同日历 |
| 折扣分布 | 与 A 同量级；4 折占比约 1% |
| 需求均值 | 与 A 差异 <10%（否则检查生成器） |

校验脚本：`experiments3/scripts/10_validate_replication.py`；输出 `results/replication_validation.json`。

### 4.3 若失败

- 先修复生成参数/路径；不得改 A。
- 若两轮仍失败，转 C：A 的训练+验证做 5 折按日分块嵌套 CV；A 测试仅 exploratory；论文标注“无独立测试集”。

## 5. 阶段 P2：切分与预处理

- B 按日期排序，前 120 天 train、第 121–150 天 val、第 151–180 天 test。
- 标签 `demand_realized`；只用 `action_valid==1` 训练/评价。
- 特征与 A 一致；标准化只在 B train 拟合。
- 保存 `results/split_manifest.json`：每 split 的日期范围、行数、有效行数、SHA256。

## 6. 阶段 P3：实现与单元测试

### 6.1 代码结构

```text
src3/
  data.py            # 读取、切分、one-hot/标准化（注明复制自 src2/data.py）
  kernel.py          # NW、LL、ESS、回退
  select_bandwidth.py # 验证集选 h、冻结配置
  evaluate.py        # 指标、bootstrap、SKU 留一、置换
  run_experiments.py # E0–E5
tests/
  test_kernel.py     # 小样本手算、ESS 恒等、回退、无泄漏
```

### 6.2 必测项

1. 小样本手算：NW 与 LL 对 3–5 个点的预测与闭式解一致（容差 1e-8）。
2. ESS 恒等：所有训练点权重相等时 ESS=n。
3. 回退：空块、权重和过小、秩不足、条件数过大均回退块均值。
4. 无泄漏：测试标签不进入 fit/select；标准化参数只来自 train。
5. 确定性：固定种子重复运行，结果哈希一致。

## 7. 阶段 P4：验证集选择与冻结

1. NW：`h=0.6` 固定（第二次作业验证集最优），不再选。
2. LL：`h ∈ {0.8,1.0,1.2,1.5}`；在 B val 上计算边界 MAE（a≤0.5）；选最小；并列取整体 MAE 小者。
3. λ：固定 `1e-3` 相对值，不选；另跑 λ∈{0,1e-6,1e-4,1e-3,1e-2} 仅作敏感性，不改变主结果。
4. 记录验证集每个 h 的边界 MAE、整体 MAE、ESS、回退率。
5. 生成 `results/frozen_config.json`：h、λ、阈值、代码 commit、数据 SHA256；此文件生成后不得再改。
6. 在打开 B test 前，把 `frozen_config.json` 与协议哈希一起提交/打 tag。

## 8. 阶段 P5：测试集一次性评价

运行 `src3/run_experiments.py --config results/frozen_config.json --split test`：

输出 `results/main_results.csv`，每行一个模型 × 指标：

- 整体 MAE、RMSE、WAPE；
- 4 折 MAE、5 折 MAE、6 折 MAE、5–6 合并 MAE、边界 MAE、0.7–1.0 内部 MAE；
- 4 折符号偏差；
- ESS 中位数/10% 分位、最大权重 99% 分位；
- 回退数、回退率、回退按折扣/SKU 分布。

同时输出 `results/test_predictions.csv`（date、store、sku、slot、discount、y、pred_nw、pred_ll、ess、fallback_flag）。

## 9. 阶段 P6：推断与稳定性

### 9.1 边界 MAE 的置信区间

脚本 `src3/evaluate.py`：

1. 过滤 4 折行；按 `date` 分组，记日期 $d$ 的行集合为 $S_d$、行数为 $n_d$；只保留 $n_d>0$ 的日；
2. 对日期索引有放回抽样，得到 $D^*$；把 $D^*$ 中所有日期的行合并，**同一日期被抽中多次时其行重复计入**；
3. 在合并行上按行级定义计算两个模型的 MAE，再取差：

$$
\Delta^*=\frac{\sum_{d\in D^*}\sum_{i\in S_d}|y_i-\hat y_{LL,i}|}{\sum_{d\in D^*}n_d}
-\frac{\sum_{d\in D^*}\sum_{i\in S_d}|y_i-\hat y_{NW,i}|}{\sum_{d\in D^*}n_d};
$$

4. 重复 2,000 次，95% CI = [2.5%, 97.5%]；单侧 p = share(`Δ*_b ≥ 0`)；
5. 输出 `results/bootstrap_boundary.json`：n_days、每日行数、每次重采样的总行数、pooled MAE_LL、pooled MAE_NW、Δ*、CI、p；另存 `results/bootstrap_boundary_replicates.csv` 便于复核。

**禁止**先算每日 MAE 再对日等权平均：每日 4 折行数不同时，这会改变统计对象，与主指标“全部 4 折行的 MAE”不一致。

边界（a≤0.5）重复同一流程；**不得**用整体 MAE 的 CI 代替。

### 9.2 稳定性

- h±20%：用冻结 h 的 0.8/1.2 倍重新预测，报告 4 折 MAE 变化；
- SKU 留一：依次排除一个 SKU 的测试行，报告 4 折 MAE 差的方向与幅度；
- 折扣置换：在块内置换折扣标签 200 次，重算“LL−NW”的 4 折 MAE 差，输出零分布与 p；
- λ 敏感性：附录表。

### 9.3 负对照

- 自适应带宽 floor/clip 在 B test 上重跑（固定规则，不调参）；
- 分块 LOO 带宽在 B val 选、B test 评价；
- 结果只用于说明“扩大带宽增加 ESS 但引入混合偏差”。

## 10. 阶段 P7：判定与报告

按 `research_design.md` 第 10 节冻结阈值判定：

- 主要 1–3 全过 → 支持 H2；否则负结果；
- 非劣性 4–6 全过 → 边界改善可接受；否则报告代价；
- 稳定性 7–9 至少 2 项 → 支持 H3。

输出：

- `reports3/experiment_analysis.md`：结果、解释、局限、偏差日志；
- `experiments3/results/decision.json`：每条阈值的 pass/fail 与证据路径；
- 论文表格只引用 `main_results.csv` 与 `bootstrap_boundary.json`，不手抄数字。

## 11. 复现命令（阶段 4 使用，当前不执行）

```powershell
python src3/simulate_replication.py
python experiments3/scripts/10_validate_replication.py
python -m unittest discover -s tests
python src3/select_bandwidth.py
python src3/run_experiments.py --stage test
python src3/run_experiments.py --stage stability
python src3/run_experiments.py --stage permutation
python src3/run_experiments.py --stage decision
```

## 12. 偏差与异常处理

- 任何偏离协议的操作（改 h 网格、改阈值、重跑测试）必须记录在 `reports3/deviations.md`：时间、原因、影响、是否改变结论。
- 代码 bug 导致重跑：保留旧结果文件，加时间戳，不覆盖。
- 若 B 的 4 折行数 <20 或有效 bootstrap 日 <20：结论降级为“探索性”，不宣称确证。
- 若回退率 >1%：报告并按 SKU/折扣分析；必要时判定 LL 不适用，不调阈值掩盖。

## 13. 交付物清单

| 文件 | 内容 |
|---|---|
| `reports3/research_design.md` | 研究设计 |
| `reports3/experiment_protocol.md` | 本协议 |
| `reports3/replication_sim_diff.md` | B 生成器与旧脚本的 diff |
| `reports3/experiment_analysis.md` | 结果分析（阶段 4 后） |
| `reports3/deviations.md` | 偏差日志 |
| `experiments3/results/frozen_config.json` | 冻结配置 |
| `experiments3/results/main_results.csv` | 主结果 |
| `experiments3/results/bootstrap_boundary.json` | 边界 CI |
| `experiments3/results/decision.json` | 阈值判定 |
| `src3/` | 代码 |
| `tests/test_kernel.py` | 单元测试 |
