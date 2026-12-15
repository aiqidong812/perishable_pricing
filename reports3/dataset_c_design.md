# 数据版本 C 设计说明（assignment 3）

## 摘要

B 的冻结判定为 `not_supported`，事后复核（多种子、固定带宽、SKU 留一）暴露两个设计缺陷：8 个 SKU 中只有 4 个在 4 折档（a=0.4）可行，且 4 折测试行只有 33 行、覆盖 20/30 天，致使预注册的「SKU 留一方向 ≥6/8」在本数据上不可评价（`deviations.md` D3）。本文件给出独立数据版本 C 的生成器修改方案（推荐方案 P2）：只改 3 个常量与 1 条切分规则——SAN 的 cost_ratio 0.42→0.36、`MARGIN_MIN` 0.15→0.05、切分 120/30/30→100/30/50 天——需求模型、行为策略（ε=0.15）、折扣网格与日历均不变。C 使用新种子 20260701，落盘于 `data/processed/version_c/`，已通过预先写死的 5 条验收门 G1–G5（测试 a=0.4 行 33→116、8/8 SKU 可达、有效日 20/30→48/50）。C 不修改 A/B 的任何文件，也不改写 B 的判定；C 的协议冻结与流程运行尚未进行。

## 1. 目的与边界

- 目的：使预注册判据在 C 上可评价、可计算——8 个 SKU 都能进入 4 折档；测试边界样本足以支撑日聚类 bootstrap 与 SKU 留一；同时不破坏 B 生成器的校准性质（waste、stockout、利润水平）。
- 边界：不改 `src3/simulate_replication.py`（B 生成器保留用于复现 B）；不改 `data/processed/bakery_pricing_log.csv`（A）与 `..._seed20250601.csv`（B）；不改 B 的 `decision.json`；C 是独立新版本，结果不得混入 B 的结论，C 的判定需在打开 C 测试结果之前另行冻结协议。
- 事实依据：B 的可行性判据在 `src3/simulate_replication.py` 第 196–197 行：`round(list_price * DISCOUNTS[j], 1) >= cost * (1 + MARGIN_MIN)`；a=0.4 要求 `cost_ratio ≤ 0.4/1.15 ≈ 0.3478`。

## 2. B 的缺陷诊断（要点）

| SKU | cost_ratio | B：a=0.4 可行 | B 测试 a=0.4 行 | C：cost_ratio | C：a=0.4 可行 | C 测试 a=0.4 行 |
|---|---|---|---|---|---|---|
| BAG | 0.34 | 是 | 9 | 0.34 | 是 | 13 |
| BGL | 0.30 | 是 | 6 | 0.30 | 是 | 14 |
| CRO | 0.32 | 是 | 13 | 0.32 | 是 | 15 |
| DAN | 0.33 | 是 | 5 | 0.33 | 是 | 17 |
| CAK | 0.35 | 否 | 0 | 0.35 | 是（毛利 14.3%） | 9 |
| SOU | 0.36 | 否 | 0 | 0.36 | 是（11.1%） | 18 |
| TOA | 0.37 | 否 | 0 | 0.37 | 是（8.1%） | 24 |
| SAN | 0.42 | 否 | 0 | 0.36 | 是（11.1%） | 6 |

- B 中 a=0.4 只由 ε=0.15 探索分支产生：整个 B 日志 177 行 a=0.4（占 0.9%），测试 33 行、20/30 天；`action_prob` 只有四个取值 {0.8714, 0.875, 0.0214, 0.025}（因可行集大小 7 或 6）。
- 多种子诊断中 `sku_direction` 通过数 0/10（自选 h 与固定 h=1.2 皆然）；即使事后放宽到边界档 a≤0.5 逐 SKU 方向，10 种子固定 h 池化也只有 3/8 改善（BGL −0.137、CAK −0.016、SAN −1.250；其余 5 个为正）。这说明 C 的设计目标是恢复判据的可评价性，不是「调 DGP 让结果变好」。

## 3. 生成器修改（推荐方案 P2）

`src3/simulate_c.py` 由 `src3/simulate_replication.py` 复制修改，差异全文见 `reports3/dataset_c_sim_diff.md`。实质改动：

| 项 | B | C | 位置（模板行号） |
|---|---|---|---|
| 随机种子 | 20250601 | **20260701**（设计试跑用 20260301–03，正式种子另选未试跑过的） | 第 24 行 |
| 输出路径 | `data/processed/bakery_pricing_log_seed20250601.csv` 等 | `data/processed/version_c/bakery_pricing_log_C_seed20260701.csv`；`experiments3/results/version_c/sim_params_seed20260701.json`、`sim_summary_seed20260701.json` | 第 25–27 行 |
| 切分 | `<=120 train / <=150 val`（120/30/30） | `<=100 train / <=130 val`（**100/30/50**；测试 2024-07-09 至 2024-08-27，验证 2024-06-09 至 2024-07-08） | 第 38 行 |
| SAN cost_ratio | 0.42 | **0.36** | 第 81 行 |
| `MARGIN_MIN` | 0.15 | **0.05** | 第 98 行 |

未改动：`N_DAYS=180`、`START=2024-03-01`、温度/季节/星期锚点、天气链、SKU 表其余 7 行、弹性、`DISCOUNTS` 网格、`EPSILON=0.15`、NB 离散度、冲击与生产噪声、安全库存区间、行为策略三项权重、预测公式。另加：A/B 覆盖守卫、输出目录自动创建、`params` 中 `version` 与 `design_changes` 元信息。

## 4. 为什么这样改

1. 可达性：把毛利下限降到 5%（仍不亏本清仓）后，CAK/SOU/TOA 在 4 折的毛利分别为 14.3%/11.1%/8.1%，均高于下限；SAN 原 cost_ratio 0.42 时 4 折价 4.8 低于成本 5.04，必须同时改其成本比，取 0.36 使毛利 11.1%（取 0.38 只有 5.3%，贴着阈值且受 `round(...,1)` 影响）。改动后 8 个 SKU 的可行集都是完整 7 档，a≥0.5 各档的可达性在 B 中本就全部成立，因此不受影响。
2. 启发式不选 0.4（有界推导）：对 `action_valid=1` 的行必有 `remain ≥ 2h`（`remain ≤ 0` 已在槽开始时就过期、不进入策略），故 `urgency_term ≤ (1 − 2/12 − 0.3)/0.7 ≈ 0.762`，`raw_d ≥ 1 − 0.55×0.762 − 0.12 = 0.461`，最近可行档仍是 0.5。所以 a=0.4 在 C 中依然只来自探索，只是从 4 个 SKU 扩到 8 个；正式 C 也验证 `heuristic_action` 最大索引为 5（0.5）、a=0.4 上的启发式行数为 0。
3. 倾向值结构更干净：8 个 SKU 可行集均为 7 档，`action_prob` 只剩两个取值 0.8714（最近档）与 0.0214（探索档），B 中为四个取值。
4. 稀疏性：a=0.4 是 ε/7≈2.14% 的事件，只能靠拉长测试窗口加行。把切分改成 100/30/50 后测试 50 天，测试 a=0.4 行约翻 3 倍、有效日从 20/30 提到 48/50，且无需改 N_DAYS 与月份常量（9 月不在 180 天窗口内）。代价是训练期 120→100 天（训练有效行 11,085→8,957），但训练 a=0.4 行因 SKU 翻倍反而从 123 增到 210（56 个 SKU×时段块，约 3.8 行/块）。
5. 被否决的备选：
   - P1（把 `EPSILON` 提到 0.30，切分不变）：3 种子试跑显示行为策略提前打折卖光——有效行 16,584→约 15,040（−9%）、waste 10.83%→7.4%、stockout 8.83%→12.3–12.7%、利润 −7%，偏离 B 的校准状态，弃用。
   - 只改 `MARGIN_MIN` 不改 SAN：SAN 仍不可达，只有 7/8 个 SKU。
   - 改 CAK/SOU/TOA/SAN 四个 SKU 的 cost_ratio 到 0.34：可行但会同时改动 4 个 SKU 的 cogs/利润校准；只改 SAN 一处更小。
   - 增加门店或增加 N_DAYS 到 210（补 9 月温度/季节常量）：前者改变共享冲击结构，后者引入两条无法校准的 9 月假设；P3（210 天、120/30/60）作为备选记录，不采用。

## 5. 设计试跑（临时目录，种子 20260301–20260303）

| | B（实际） | P1：ε=0.30、120/30/30 | P2：100/30/50 | P3：210 天、120/30/60、补 9 月 |
|---|---|---|---|---|
| 测试有效行 | 2,720 | 2,489–2,530 | 4,474–4,508 | 5,356–5,436 |
| 测试 a=0.4 行 | 33 | 93–116 | 84–102 | 100–129 |
| 有 a=0.4 的 SKU / 单 SKU 最少行 | 4/8 / 0 | 8/8 / 5 | 8/8 / 6 | 8/8 / 5 |
| 有 a=0.4 的有效日 | 20/30 | 28–30/30 | 40–45/50 | 48–55/60 |
| 边界档 a≤0.5 测试行 | 116 | 211–238 | 221–245 | 236–272 |
| waste_rate | 10.83% | 7.4% | 10.2–10.3% | 9.9–10.5% |
| stockout_row_share_valid | 8.83% | 12.3–12.7% | 9.5–9.6% | 9.3–9.6% |
| total_profit | 447,013 | 413–417k | 442–453k | 518–527k（210 天） |

（试跑原始文件在 `C:\Users\Lenovo\AppData\Local\Temp\c_trial\`，不在仓库内。）

## 6. 正式 C（seed 20260701）与验收门 G1–G5

产物：`data/processed/version_c/bakery_pricing_log_C_seed20260701.csv`
sha256：`43fc663372fdb3b33b47a3c4a735ba180dd143df5f6e0ae1cca3801b5e014d3c`
规模：20,160 行（2 店 × 8 SKU × 180 天 × 7 时段），38 列；train 11,200 / val 3,360 / test 5,600 行；`action_valid=1` 16,122 行（train 8,957 / val 2,719 / test 4,446）；`inv_balance_violations=0`。
分档：train a=0.4 210 行（a≤0.5 468）；val a=0.4 60 行（a≤0.5 137）；test a=0.4 116 行（a≤0.5 224）。
验收脚本：`experiments3/scripts/22_c_acceptance_gates.py`，结果 `experiments3/results/version_c/c_acceptance_gates.json`（`overall_pass: true`）。检查只看动作协变量/计数与生成器 summary，不拟合模型、不涉及测试评估结果。

| 门 | 内容 | 实际值 | 结果 |
|---|---|---|---|
| G1 | 8/8 SKU 有 a=0.4 测试行；≥6 个 SKU 各 ≥5 行；总数 ≥70 | 8/8；8 个 SKU 各 ≥6（最少 SAN 6）；116 | PASS |
| G2 | 有 a=0.4 的有效日 ≥35/50；不触发 <20 行或 <20 天降级 | 48/50；未触发 | PASS |
| G3 | 边界档 a≤0.5 测试行 ≥180；每 SKU ≥10 | 224；每 SKU 16–53 | PASS |
| G4 | 启发式不选 0.4；`action_prob` 仅 {0.8714, 0.0214}；各 SKU 最低折扣为 0.4 | 启发式最大索引 5、a=0.4 行 0；{0.0214, 0.8714}；8/8 | PASS |
| G5 | waste_rate ∈ [0.09, 0.12]；stockout_valid ≤ 0.11；total_profit 在 B 的 447,012.91 ±3% 内 | waste 0.0999（B 0.1083）；stockout 0.0994（B 0.0883）；profit 446,591.81（−0.09%） | PASS |

测试 a=0.4 逐 SKU：BAG 13、BGL 14、CAK 9、CRO 15、DAN 17、SAN 6、SOU 18、TOA 24。
测试边界 a≤0.5 逐 SKU：BAG 53、BGL 22、CAK 22、CRO 26、DAN 23、SAN 16、SOU 28、TOA 34。

## 7. 协议配套（打开 C 测试结果前冻结；已冻结）

冻结结果见 `reports3/version_c_protocol.md`：`frozen_config_C.json` 已写出（sha256 `ae67a557…c9e9`），LL h=1.5 由验证集按规则选出；流水线已加 `--version {B,C}`。C 测试集尚未评价。

1. 新建 `experiments3/results/version_c/frozen_config_C.json`（数据 sha256、阈值表不变、选择规则不变：min validation boundary MAE a≤0.5，平手取 min overall）与 C 协议正文；阈值不得因 C 的结果调整。
2. 判定代码路径：`src3/run_experiments.py`、`select_bandwidth.py`、`evaluate.py` 的 `OUT` 与 `src3/data.py` 的 `B_CSV` 均为硬编码。跑 C 时要加显式 `--version C`（或等价参数）指向 `experiments3/results/version_c/`，不得写 `experiments3/results/` 根下的 B 结果文件；改动后的代码哈希写入 `frozen_config_C.json`（与 B 的哈希互不覆盖）。
3. 第 8 项 SKU 留一的可评价定义写死：只对有 4 折测试行的 SKU 计票（`delta_all_other < 0` 为方向一致），要求 ≥6/8 且无 SKU 恶化 >0.2；可评价 SKU 数 <6 记不通过（不可评价）——把 D3 的文字说明变成显式规则。
4. 稳定性聚合规则：`research_design.md`/`experiment_protocol.md` §10 写「7–9 至少满足 2 项」，而 `make_decision` 实现为四个 check 全过。C 协议按文档口径写死并让判定代码一致：第 7 项（h±20%）、第 8 项（方向一致**且**无恶化 >0.2）、第 9 项（置换 p<0.05）三项中 ≥2 项通过即稳定性通过。B 的 `decision.json` 不动，此不一致记入 `deviations.md` D10。
5. C 仅作为新版本独立报告；论文中若引用 C，需注明它是针对 D3 覆盖缺陷重新设计、重新预注册的数据版本，不与 B 的结果合并做双重计数。

## 8. 产物与复现命令

仓库内新增文件：

- `src3/simulate_c.py`（C 生成器）
- `data/processed/version_c/bakery_pricing_log_C_seed20260701.csv`（3.08 MB）
- `experiments3/results/version_c/sim_params_seed20260701.json`、`sim_summary_seed20260701.json`
- `experiments3/scripts/22_c_acceptance_gates.py`
- `experiments3/results/version_c/c_acceptance_gates.json`
- `experiments3/results/version_c/selection.csv`、`frozen_config_C.json`（冻结配置）
- `reports3/dataset_c_design.md`（本文件）、`reports3/dataset_c_sim_diff.md`、`reports3/version_c_protocol.md`

复现（仓库根目录，`py` 为 Windows Python 启动器）：

```
python src3/simulate_c.py
python experiments3/scripts/22_c_acceptance_gates.py
```

## 9. 尚未做的事与已知局限

- 已冻结 C 的 `frozen_config_C.json`（LL h=1.5，网格上界）并给流水线加了 `--version {B,C}`（见 `reports3/version_c_protocol.md`、`deviations.md` D11）；已在 C 测试集上按四步执行一次性评价（2026-12-15），判定 `not_supported`：4 折相对改善 3.30%、bootstrap CI [−0.5959, +0.1493]、内部档 +0.0912 与整体 +0.0816 未过非劣、冻结记录中稳定性三项仅 SKU 留一通过（8/8 可评价、8/8 方向一致）；详见 `version_c_protocol.md` §6 与 `experiments3/results/version_c/decision.json`。D12 更正：原置换实现置换了错误的列（`inventory_start`），按 `discount_rate` 重跑（探索性，新文件 `permutation_discount_rate_fixed.json`）p=0.004975，修正后 item9 通过、稳定性 2/3，但主判据未过，verdict 不变。
- 选出的 h=1.5 位于候选网格 `[0.8, 1.0, 1.2, 1.5]` 上界，且该 h 的验证集整体 MAE（2.6076）略高于 NW（2.5927）；按冻结规则不扩网格、不回调，作为 C 方案既定的选参结果保留并如实报告。
- C 的期望功效是量级估计：4 折测试行 116、簇天数 48，按行数缩放 Δ 的 bootstrap SE 大致较 B（0.36）降到 0.2 附近，但日聚类相关结构需由 C 实际 bootstrap 给出；SAN 的 4 折行仍最少（6 行），其在留一检验中的权重小是设计上可接受的。
- 切分改变使训练期由 120 天缩为 100 天（训练有效行 8,957 对 B 的 11,085），验证期与测试期的日历区间随之平移；这是新版本 C 的固定设计，不回溯修改 B。
- `MARGIN_MIN=0.05` 与 `SAN cost_ratio=0.36` 是行为策略/成本参数的工程选择，不是从外部数据校准得到的；已在 `params` 的 `design_changes` 中显式记录。
