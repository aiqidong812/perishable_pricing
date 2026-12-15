# 数据版本 C 预注册协议（冻结记录）

## 摘要

本文件是数据版本 C 的预注册协议与冻结记录，配套冻结文件 `experiments3/results/version_c/frozen_config_C.json`。C 的数据生成器修改与验收见 `reports3/dataset_c_design.md`。协议阈值与 B（`experiments3/results/frozen_config.json`）逐项相同、不因任何 C 的结果调整；与 B 的预注册差异只有两处口径修订——SKU 留一的「可评价」定义与稳定性聚合规则（对应 `deviations.md` D10）——以及数据版本本身。冻结时刻为 2026-12-15（本地），冻结后 C 的**测试集尚未评价**；下一步是按本文件第 5 节的命令对 C 测试集做一次性评价。

## 1. 冻结对象与哈希

| 对象 | 路径 | sha256 |
|---|---|---|
| 数据 C | `data/processed/version_c/bakery_pricing_log_C_seed20260701.csv` | `43fc663372fdb3b33b47a3c4a735ba180dd143df5f6e0ae1cca3801b5e014d3c` |
| 冻结配置 | `experiments3/results/version_c/frozen_config_C.json` | `ae67a557c110a8d53a029acf6f1dcd28077be035396867620f962cce49e7c9e9` |
| 选择记录 | `experiments3/results/version_c/selection.csv` | `48a697711e58108742f263af32ddb9026f0b7972628df457d008c797171e6f42` |
| 数据验收 | `experiments3/results/version_c/c_acceptance_gates.json` | G1–G5 全过（`overall_pass: true`） |
| 代码快照 | `src3/*.py` 的排序拼接哈希（`code_files_sha256`，8 个文件：data、evaluate、kernel、run_experiments、select_bandwidth、simulate_c、simulate_multiseed、simulate_replication） | `44357678d8bb0ef4e3cc2c73fb7b6f794ad127cbf2d20ba07e76f3c5ce5eaa4a` |

代码处于分支 `assignment3_multiseed`，基线 commit `e9b8b9e663ecf5c12ca31674e78fb870e9046aa8` + 未提交工作树改动；冻结以 `code_files_sha256` 为准。冻结后不得再修改 `src3/*.py` 或上述数据文件；确需修改须记入 `deviations.md` 并注明冻结哈希失效。

## 2. 数据与切分

- 生成器：`src3/simulate_c.py`（seed `20260701`；P2 方案：`split` 100/30/50 天、SAN `cost_ratio` 0.36、`MARGIN_MIN` 0.05；其余 DGP 与 B 相同）。
- 规模：20,160 行（2 店 × 8 SKU × 180 天 × 7 时段）；train 11,200 / val 3,360 / test 5,600 行；`action_valid=1` 分别为 8,957 / 2,719 / 4,446 行。
- 日期：train 2024-03-01 至 2024-06-08，val 2024-06-09 至 2024-07-08，test 2024-07-09 至 2024-08-27。
- 4 折档（a=0.4）行数：train 210、val 60、test 116（测试覆盖 48/50 天、8/8 SKU 各 ≥6 行）；边界档（a≤0.5）测试 224 行。
- 特征与矩阵：与 B 相同——`src3/data.py` 的 35 维特征（`CAT`+`NUM`），核列 `kernel_cols = [32, 33]`（标准化 `discount_rate`、`inventory_start`），`action_valid=1` 后按 `split` 取 train/val/test，编码器只在 train 上拟合。

## 3. 阈值（与 B 逐项相同，冻结前不得改）

| 分组 | 判据 | 阈值 |
|---|---|---|
| 主要（全过才 supported） | 4 折 MAE 相对改善 | ≥ 0.08 |
| | 4 折 MAE 差按日聚类 bootstrap 95% CI 上界 | < 0.0 |
| | 4 折符号偏差绝对值 | ≤ 3.3 |
| 非劣性（全过） | 5–6 折合并 MAE 恶化 | ≤ 0.10 |
| | 内部档（a≥0.7）MAE 恶化 | ≤ 0.03 |
| | 整体 MAE 恶化 | ≤ 0.02 |
| 稳定性（7/8/9 三项中 ≥2 项，见 §4） | 7：h±20% 时 4 折 MAE 变化 | ≤ 0.05 |
| | 8：SKU 留一方向一致 ≥6/8 且无 SKU 恶化 >0.2 | 见 §4 |
| | 9：块内折扣置换单侧 p | < 0.05 |

- 模型与带宽：NW `h=0.6`（同 B）；LL 带宽由 C 验证集按冻结规则选择——`min validation boundary MAE (a≤0.5); tie → min overall MAE`（`src3/select_bandwidth.py --version C`），在网格 `[0.8, 1.0, 1.2, 1.5]` 上选出 **LL `h = 1.5`**，`lambda_rel = 1e-3`，ridge 仅作用于斜率。
- 选择记录（C 验证集 2,719 行，边界档 137 行，4 折档 60 行）：

| 模型 | val overall MAE | val boundary MAE | val a04 MAE | val a04 bias | ess_med |
|---|---|---|---|---|---|
| NW h=0.6 | 2.5927 | 7.4311 | 9.8511 | −6.5635 | 112.9 |
| LL h=0.8 | 2.5863 | 7.5041 | 9.5888 | −3.9392 | 133.0 |
| LL h=1.0 | 2.5851 | 7.2758 | 9.3591 | −4.4921 | 145.1 |
| LL h=1.2 | 2.5914 | 7.1308 | 9.1534 | −5.1600 | 154.2 |
| LL h=1.5 | 2.6076 | **7.0977** | 9.0838 | −5.7644 | 164.2 |

  按冻结规则（边界 MAE 最小）选定 h=1.5，它落在网格上界，且其验证集整体 MAE 高于 NW；这是冻结规则的直接结果，不据此改网格或改选择规则。测试结果如何由 §5 的一次性评价回答。

## 4. 相对 B 仅有的两处口径修订（在 C 测试打开前冻结）

1. **SKU 留一「可评价」定义**：只对在 4 折测试档（a=0.4）有 ≥1 行测试行的 SKU 计票（`sku_leave_one_out` 本身会跳过 0 行 SKU，故可评价 SKU 数 = `sku_loo.csv` 行数）；方向一致指该 SKU 的 `delta_all_other < 0`（排除该 SKU 的 4 折行后 LL−NW 的 MAE 差仍为负）；判据要求方向一致数 ≥6/8 且 `max(delta_all_other) ≤ 0.2`；可评价 SKU 数 <6 记不通过（不可评价）。`decision.json` 的 `checks.sku_direction` 增加 `evaluable_skus` 字段，另在顶层记录 `evaluable_skus`。
2. **稳定性聚合规则**：按 `research_design.md` / `experiment_protocol.md` §10 的文字口径实现为三项、≥2 项通过即稳定性通过——第 7 项 `h_perturb`；第 8 项 = `sku_direction` **且** `sku_max_worsen`；第 9 项 `permutation_p`（`<0.05`）。`decision.json` 的 `stability_items` 记录三项各自的布尔值。B 当时的实现是四个 check 全过（`deviations.md` D10），B 的 `decision.json` 保持原样不改写。

其余规则与 B 一致：主判定三项 + 非劣性三项全过才可能 `supported`；`verdict` 仍为 `supported` / `boundary_gain_with_interior_cost`（仅主要三项通过）/ `not_supported`；bootstrap 为按日聚类、重采样日期后合并行按行级 MAE 计算，4 折与边界档各 2,000 次；置换 200 次；`MC_SEED = 20260701`（bootstrap 与置换；记录于 `frozen_config_C.json` 的 `decision_rules.mc_seed`）。

## 5. 版本切换与一次性评价命令（仓库根目录，`py` 为 Windows 启动器）

版本切换已实现且默认行为保持 B：

- `src3/data.py`：新增 `C_CSV` 与 `csv_for(version)`、`results_dir_for(version)`、`config_for(version)`；B 的路径与常量不变。
- `src3/select_bandwidth.py`、`src3/run_experiments.py`：新增 `--version {B,C}`（默认 `B`）。`B` 时输出到 `experiments3/results/`、配置 `frozen_config.json`、MC 种子 20250601；`C` 时输出到 `experiments3/results/version_c/`、配置 `frozen_config_C.json`、MC 种子 20260701，bootstrap 明细显式写入 C 目录（`out_dir=OUT`），不会覆盖 B 的 `bootstrap_*`、`test_predictions.csv` 等文件。

下一步（C 测试集一次性评价，按顺序执行、每条只跑一次）：

```
python src3/select_bandwidth.py --version C          # 已完成（本文件 §1 冻结）
python src3/run_experiments.py --version C --stage test
python src3/run_experiments.py --version C --stage stability
python src3/run_experiments.py --version C --stage permutation
python src3/run_experiments.py --version C --stage decision
```

（`--stage all` 会跑 test+stability+permutation，但不包含 decision，故建议按上面四条显式执行。）评价前会校验 C 数据 sha256 与 `frozen_config_C.json` 一致，不一致直接拒绝运行。

## 6. 当前状态与纪律

- 已冻结：数据 C、G1–G5 验收、`frozen_config_C.json`（含 h=1.5、阈值、决策规则、MC 种子、代码哈希）、选择记录。
- 已执行（2026-12-15，四步各跑一次，未重跑）：test/stability/permutation/decision 全部产出写入 `experiments3/results/version_c/`，判定 `not_supported`（primary / noninferiority / stability 均未通过）。
  - 测试集 NW 整体 2.5642 / 4 折 7.3385；LL 整体 2.6458 / 4 折 7.0964；4 折相对改善 3.30%（<8%），bootstrap 4 折 CI [−0.5959, +0.1493]（上界 >0，p=0.1165，116 行/48 天），边界 CI [−0.4701, +0.1208]（p=0.1265，224 行/50 天）；|bias_0.4|=2.60（过 ≤3.3）。
  - 非劣性：5–6 折 +0.0768（过 ≤0.10）；内部档 +0.0912（未过 ≤0.03）；整体 +0.0816（未过 ≤0.02）。
  - 稳定性三项：item7 h_perturb 0.0625 未过（≤0.05）；item8 SKU 留一通过（8/8 可评价且 8/8 方向一致，max delta_all_other = −0.1638）；item9 置换 p=0.6418 未过（冻结记录）。三项仅 1 项通过（<2）。
  - D12 更正（事后探索性）：原置换实现置换了错误的列（`inventory_start` 而非 `discount_rate`）。按修正列重跑（`permutation_discount_rate_fixed.json`，200 次，种子 20260701）得观测增益 0.2421、零分布均值 −0.0245、q95 0.1539、单侧 p=0.004975；修正后 item9 通过、稳定性为 2/3 通过，但主判据与非劣性仍失败，verdict 仍为 `not_supported`。冻结的 `decision.json` 与原始置换文件不改写。
  - 负控制（探索性）：adaptive floor/clip 20/50/100 的 4 折 MAE 10.88–15.37；block_cv 4 折 7.2125、整体 2.5633。
- 纪律：C 的结果独立于 B 报告，不合并进 B 的次数；C 的阈值与规则不因结果修改；B 的 `frozen_config.json`、`decision.json` 与数据文件保持不变（B 仅作只读参照）。
- 单元测试：`python -m unittest discover -s tests` 在版本切换改动后 8/8 通过；`select_bandwidth.py --version C` 只读取 C 的 train/val，不触碰测试行。
