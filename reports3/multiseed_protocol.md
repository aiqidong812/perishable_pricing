# 多种子复制协议（multi-seed replication）

版本：v1（2026-12-15）。本文件记录第三次作业主判定之后的**新增分析**，不修改任何已冻结的阶段 4 产物。

## 1. 目的与边界

- 目的：论文结论指出“在 33 条 4 折测试行、20 个营业日的样本量下，估计精度不足以把方向性证据转化为稳定的性能优势”。本协议用**独立随机种子**重做整条冻结流程，检验该负结果在别的随机实现上是否稳定，并把 4 折行数池化到可支撑更窄区间的规模。
- 不做：不修改 `experiments3/results/` 下的冻结产物（`frozen_config.json`、`main_results.csv`、`bootstrap_*.json`、`decision.json` 等）；不修改 `src3/` 下已有模块；不改判据阈值；不改数据生成过程、行为策略与切分规则；不把 B 的判定改写为“通过”。
- 判据来源：每个种子的判定仍使用 `experiments3/results/frozen_config.json` 里冻结的十项阈值，脚本只读取、不重写。

## 2. 数据版本

| 版本 | 文件 | 种子 | 用途 |
|---|---|---|---|
| B 确证（已冻结） | `data/processed/bakery_pricing_log_seed20250601.csv` | 20250601 | 阶段 4 一次性评价，**只读** |
| M 多种子（新增） | `data/processed/multiseed/log_seed<seed>.csv` | 20250602–20250610 | 本协议 |

生成方式：`src3/simulate_multiseed.py`（`src3/simulate_replication.py` 的逐字复制，仅种子与输出路径改为 `argv[1]`，差异见 `reports3/multiseed_sim_diff.md`）。脚本内置守卫，若输出路径等于冻结数据 B 的路径则直接退出。

## 3. 每个种子执行的流程

与阶段 4 完全同构，每个种子独立走一遍：

1. 生成数据并做八项校验（行数 20,160、列数 38、无缺失、无重复主键、每组 7 行、切分 13,440/3,360/3,360、账实差为 0、日历一致），写入 `seed<seed>/manifest.json`；任一项不通过即中止。
2. **仅用该种子的验证集**在 $h\in\{0.8,1.0,1.2,1.5\}$ 中按边界 MAE 最小选 LL 带宽（并列取整体 MAE 最小），写入 `seed<seed>/selection.csv` 与 `seed<seed>/frozen_config.json`。
3. 测试集一次性评价 NW（固定 $h=0.6$）与 LL，写入 `seed<seed>/main_results.csv`、`seed<seed>/test_predictions.csv`。
4. 按日聚类、合并行的 bootstrap（4 折与边界各 2,000 次），写入 `seed<seed>/bootstrap_*.json`。
5. 稳定性（$h\times0.8$、$h\times1.2$）、SKU 留一、折扣置换（200 次）。
6. 用冻结阈值做判定，写入 `seed<seed>/decision.json`。

## 4. 汇总产物

| 文件 | 内容 |
|---|---|
| `experiments3/results/multiseed/summary.csv` | 每个种子一行：4 折行数与日数、选定 $h$、NW/LL 的 4 折 MAE、差值与相对改善、bootstrap 区间、各项判据取值、三类通过标志、判定 |
| `experiments3/results/multiseed/pass_rate.json` | 各判定计数、三类通过计数、逐项判据通过计数、池化结果 |
| `experiments3/results/multiseed/pooled_new/` | 仅新种子（不含 B）的池化 4 折/边界 bootstrap |
| `experiments3/results/multiseed/pooled_all/` | 含 B 在内的池化结果 |

池化口径：把每个种子的测试集预测按行拼接，日期改写为 `<seed>_<date>` 作为聚类键，因此 bootstrap 仍按“日”重采样、仍对合并行求 MAE，与单种子口径一致。

## 5. 运行

在仓库根目录执行：

```powershell
python experiments3/scripts/20_multiseed.py
python experiments3/scripts/20_multiseed.py --seeds 20250601
python experiments3/scripts/20_multiseed.py --skip-permutation
```

默认种子为 `20250601`（复现校验）加 `20250602`–`20250610`（9 个新种子）。单种子耗时约 2.5 分钟（含 200 次置换），10 个种子约 25 分钟。

## 6. 校验记录

以 `20250601` 运行本脚本，与冻结产物逐项比对（2026-12-15）：

- 生成的 `data/processed/multiseed/log_seed20250601.csv` 与冻结数据 B 的 SHA256 相同（`b57ae2ad4eb69770a82233da90c9b356de8f23d95b602d846d78c1d581df0e52`）；
- `main_results.csv` 的 NW/LL 全部指标与冻结文件一致；
- bootstrap 4 折区间 `[-1.3203, +0.0832]`、置换 $p=0.004975$、十项判据取值与 `decision.json` 逐项一致，判定同为 `not_supported`。

因此本脚本与阶段 4 的实现等价，差异只来自随机种子。

## 7. 已知限制

- 池化估计把不同种子的样本当作可交换的独立同分布样本；若种子之间存在系统性差异（例如某个种子的天气链更极端），池化区间会偏窄。`summary.csv` 保留了逐种子结果，应与池化结果一并阅读。
- 判据 `sku_direction ≥ 6/8` 在任何种子下都不可能通过：毛利下限 1.15 倍成本决定了只有 BAG、BGL、CRO、DAN 四个 SKU 的可行最低折扣为 0.4。该项在多种子结果中同样记为不通过，属结构性限制而非样本量问题。
- 判据 `h_perturb ≤ 0.05` 的绝对阈值低于 33 行 4 折 MAE 差值的噪声水平（配对标准误约 0.27–0.40），加种子同样不会改变这一项。
