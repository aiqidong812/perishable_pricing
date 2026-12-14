# src3

第三次作业的模型、选参与评价代码。阶段 4 已完成，B 测试集只评价一次。

| 文件 | 作用 |
|---|---|
| `simulate_replication.py` | 复制 `scripts/05_simulate.py`，仅改种子 20250601 与三个输出路径；diff 见 `reports3/replication_sim_diff.md` |
| `data.py` | 读取、有效行过滤、切分、one-hot/标准化；特征口径与 `src2/data.py` 一致，注明来源 |
| `kernel.py` | 固定带宽 NW、局部线性 LL、ESS、最大权重、ridge 与回退；含负对照函数 |
| `select_bandwidth.py` | 只用 B train/val 选 h，写 `frozen_config.json` |
| `evaluate.py` | 分档指标、按日聚类合并行 bootstrap、SKU 留一 |
| `run_experiments.py` | 一次性 B 测试、h 扰动、负对照、置换、decision |

关键口径：

- NW：sku×slot 块、Gaussian、标准化 `discount_rate` 与 `inventory_start` 两维、h=0.6；块均值/全局均值回退。
- LL：同样的块与核，局部一阶项；ridge 只加在斜率上，λ_rel=1e-3；n<4、秩不足、条件数过大、权重和过小回退块均值。
- 4 折 = `discount_rate == 0.4`；边界 = `discount_rate <= 0.5`；标签 = `demand_realized`，不是 `units_sold`。
- 测试集只在配置冻结后评价一次；测试后没有改 h、阈值或评价口径。

判读见 `reports3/experiment_analysis.md`；主判定为 `not_supported`，负结果保留。
