# 阶段 4 偏差与异常记录

本文件记录相对 `reports3/experiment_protocol.md` 的偏离。所有偏离均在报告中保留，不覆盖旧结果。

## D1. 整体 MAE 阈值由绝对 2.52 改为相对 +0.02（测试前）

- 时间：B 测试集评价前。
- 原因：2.52 来自 A 的 NW 整体 MAE；B 是独立生成数据，整体水平可能不同（B 的 NW 为 2.5360），用 A 的绝对值会把数据生成差异误判为方法差异。
- 处理：`frozen_config.json` 冻结为 `overall_mae_increase_max=0.02`，即 LL−NW ≤0.02；`research_design.md` 同步。该修改在读取 B 测试指标前完成。
- 影响：不改变结论；即使按 2.52 绝对值，LL 2.5585 也不通过。

## D2. 协议中的 `select.py` 更名为 `select_bandwidth.py`

- 原因：脚本名 `select.py` 在 `src3/` 内运行时遮蔽 Python 标准库 `select`，导致 pandas 循环导入（`AttributeError: partially initialized module 'pandas' has no attribute 'read_csv'`）。
- 处理：改名；协议命令同步为 `python src3/select_bandwidth.py`。
- 影响：无数值影响；选参结果可复现。

## D3. SKU 留一的“≥6/8”在本数据上不可评价

- 事实：B 测试集只有 4 个 SKU（BAG、BGL、CRO、DAN）有 a=0.4 行；另外 4 个 SKU 的 4 折行数为 0。
- 处理：保留预先写的 6/8 阈值，`decision.json` 记为不通过，同时在 `experiment_analysis.md` 明确写“4/4 可评价 SKU 方向为改善，但 6/8 不可评价”。
- 影响：不把不可评价写成通过；由于主判定已失败，不改变总体结论。

## D4. 测试后修正 decision.json 序列化（不影响预测）

- 时间：B 测试与稳定性/置换完成后。
- 现象：`make_decision` 写 JSON 时遇到 `numpy.bool_`，`TypeError: Object of type bool is not JSON serializable`。
- 处理：仅在 `json.dumps` 增加 `default=bool`。该修改只影响 `decision.json` 的写出，不重新拟合、不重新预测、不改任何指标。
- 影响：`frozen_config.json` 的 `code_files_sha256` 是修正前的哈希；预测与评价代码未变，`main_results.csv`、`test_predictions.csv`、bootstrap 与稳定性文件均未重算。此处如实记录代码哈希与最终 `src3/run_experiments.py` 不完全一致。

## D5. 测试后增加带宽诊断（探索性）

- 时间：主判定完成后。
- 内容：在 B 测试集上补跑 NW h=0.6/0.8/0.96/1.0/1.2/1.44/1.5 与 LL h=0.96/1.2/1.44，输出 `posthoc_bandwidth.csv`。
- 性质：事后、探索性，不参与主判定，不用于改 h 或改阈值。
- 目的：区分“LL 改善只是带宽更大”与“局部线性项起作用”。结果显示 NW 放大 h 反而更差，LL 在 0.96 更好，说明局部线性项有作用，但选参不稳；详见 `experiment_analysis.md` 第 6 节。

## D6. B 的有效测试行数与设计预估不同

- 设计按 A 的 2,705 行预估；B 实际为 2,720 行（4 折 33 行，边界 116 行，20/30 天）。
- 处理：按实际行数评价；`split_manifest.json` 与 `replication_validation.json` 记录实际值。未改切分、未改评价口径。
- 影响：4 折/边界行数仍高于协议降级门槛（<20 行或 <20 天），不触发“探索性降级”；但样本仍很小，CI 宽。

## D7. 早期 50 次 bootstrap 试跑文件被删除

- `experiments3/results/bootstrap_a04.json` 与 replicates 曾在验证 smoke test 中以 50 次生成；正式测试前删除，正式运行为 2,000 次，种子 20250601。
- 影响：最终文件均为 2,000 次；无 50 次结果残留。

## D8. 未修改前两次作业

- `paper2/`、`src2/`、`experiments2/` 未改动；`assignment3` 仍从 `main` 创建，未合并 `assignment2_review`。
- `src3/data.py` 的特征/切分定义参考 `assignment2_review` 的 `src2/data.py`，但文件为新增副本，未修改原文件。

## D9. 单元测试曾覆盖 bootstrap 的 replicates CSV（已修复）

- 现象：`tests/test_kernel.py` 的 `TestBootstrap` 用 `n_boot=20` 调用生产函数，函数默认写入 `experiments3/results/`，把正式的 2,000 次 `bootstrap_a04_replicates.csv` 覆盖成 20 行。`bootstrap_a04.json` 未被覆盖，仍是 2,000 次、n_boot=2000。
- 处理：给 `bootstrap_pooled_day` 增加 `out_dir` 参数；测试改用 `tempfile.TemporaryDirectory()`，不再写生产目录。随后用冻结的 `test_predictions.csv` 重跑 `scripts/13_rebuild_bootstrap.py`，恢复 4 折与边界的 2,000 次 JSON/CSV；恢复后的 Δ、CI、p 与 `decision.json` 中的数值一致。
- 影响：未重新拟合、未改预测、未改主结果；仅恢复被测试覆盖的明细文件。`src3/evaluate.py` 的代码哈希因此与 `frozen_config.json` 记录不同。

## D10. 折扣置换检验修正置换列（测试后修正，主判定不变）

- 时间：2026-12-15，B 测试与冻结判定完成之后。
- 现象：`src3/run_experiments.py` 的 `--stage permutation` 取 `kernel_cols[1]=33`，对应标准化期初库存；按 `select_bandwidth.py` 的 `num_off+1=32`，折扣率才是 32。文件名 `permutation_discount.*`、论文 4.6 与 `experiment_analysis.md` 5.3 均写「置换折扣列」，解释与实现不符。
- 处理：改为 `kernel_cols[0]`，固定种子 20250601 重跑 200 次重排；JSON 增加 `permuted_col`、`permuted_feature`、`p_resolution` 三个记录字段，便于核验。
- 结果：零分布均值由 −0.3426 变为 −0.0611，95% 分位由 0.2638 变为 0.2887，最大值 0.5434 仍小于观测增益 0.6228；`p_one_sided` 仍为 0.004975（=1/201，200 次重排可达到的最小值）。`main_results.csv`、`test_predictions.csv`、bootstrap 与稳定性文件逐字节未变。
- 影响：`decision.json` 的 `permutation_p` 与 `not_supported` 主判定不变；论文 4.6 与分析报告 5.3 改用新的零分布数字并说明分辨率下限。

## D11. 同带宽归因补充实验与 A/B 双种子对照（探索性）

- 时间：主判定完成后；A、B 均为仓库已有数据，未读取新的测试标签来源。
- 内容：新增 `experiments3/scripts/14_same_bandwidth_ab.py`，用正式 `src3` 实现在 A 与 B 上按 $h\in\{0.6,0.96,1.2,1.44\}$ 评估 NW/LL，输出 `same_bandwidth_ab.csv`。
- 性质：归因补充、探索性；不修改 `frozen_config.json`、`decision.json` 或任何冻结结果，不重选正式带宽、不调阈值、不重判主结论。
- 结果：$h=0.6$ 时 LL 反而更差（4 折差 A +0.4195、B +0.5857）；$h\ge0.96$ 时 LL 在 4 折与整体上一致优于同带宽 NW，A/B 方向一致。正式方案的 4 折改善在两个种子上方向一致（A −9.0%、B −5.04%），整体口径反转（A 上 LL 好 0.0138，B 上差 0.0225）。
- 影响：主判定仍为 `not_supported`；论文 4.7 与分析报告据此补归因、种子间稳定性与功效讨论。

## D12. 冻结配置中的代码哈希明确为记录字段

- 现象：`frozen_config.json` 的 `code_files_sha256` 与 `code_commit` 写入后从未在运行时校验；D4/D9 已如实记录测试后的代码哈希漂移。
- 处理：新增 `--stage drift`，按与 `select_bandwidth.py` 相同的摘要算法打印冻结值与当前值；`--stage test`/`decision`/`all` 也打印该对照。字段定位为「记录用，不作运行时校验」，不阻断评价，避免留下一个看似生效、实际无效的冻结门禁。
- 影响：无数值影响；当前摘要 `390334d5...` 与冻结值 `9f391554...` 不一致，原因见 D4/D9/D10。
