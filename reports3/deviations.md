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

## D10. 稳定性聚合规则在设计文档与判定代码间不一致（仅记录，不改 B 判定）

- 事实：`research_design.md` §10 与 `experiment_protocol.md` §10 写“稳定性 7–9 至少满足 2 项”，而 `src3/run_experiments.py:make_decision`（第 163–166 行）把稳定性实现为四个 check 全过（`s_ok = all(...)`，并将第 8 项拆成 `sku_direction` 与 `sku_max_worsen` 两个 check）。
- 处理：B 的 `decision.json` 维持原样（主判定已失败，总体结论不受影响）；不重算、不改写 B 的判定文件。
- 影响：C 版本协议在打开 C 测试前二选一写死：按文档口径“第 7/8/9 项中 ≥2 项通过，第 8 项 = 方向一致且无恶化 >0.2”，并同步实现判定代码（见 `reports3/dataset_c_design.md` 第 7 节）。

## D11. C 版本切换改动共享脚本（B 的行为与产物不变，B 代码快照哈希漂移）

- 时间：C 数据通过 G1–G5 之后、打开 C 测试之前。
- 改动：`src3/data.py` 增加 `C_CSV`、`csv_for`、`results_dir_for`、`config_for`；`src3/select_bandwidth.py` 与 `src3/run_experiments.py` 增加 `--version {B,C}`（默认 `B`）。B 仍读写 `experiments3/results/` 与 `frozen_config.json`，NW h=0.6、bootstrap/置换种子 20250601、阈值表、选择规则、判定聚合（四个 check 全过）均不变；C 读写 `experiments3/results/version_c/` 与 `frozen_config_C.json`，bootstrap/置换种子 20260701，判定按 `version_c_protocol.md` 第 4 节的两处口径修订实现（SKU 可评价定义、稳定性三项 ≥2）。
- 防覆盖：`run_experiments.py` 调用 `bootstrap_pooled_day` 时显式传 `out_dir=OUT`（C 目录），避免默认写入 B 的 `bootstrap_*` 文件；`make_decision` 接收 `version` 参数，`decision.json` 仍只写入各自版本目录。`src3/evaluate.py` 未改动。
- 验证：`tests/test_kernel.py` 8/8 通过；`experiments3/results/` 根目录下 B 的 `frozen_config.json`、`decision.json`、`main_results.csv` 等文件未被修改（git status 无改动）；A/B 数据 CSV 未改动。
- C 冻结：`experiments3/results/version_c/frozen_config_C.json`（sha256 `ae67a557c110a8d53a029acf6f1dcd28077be035396867620f962cce49e7c9e9`），`selection.csv` 按冻结规则在 C 验证集上选出 LL h=1.5（网格上界）；`code_files_sha256` 记为 `44357678d8bb0ef4e3cc2c73fb7b6f794ad127cbf2d20ba07e76f3c5ce5eaa4a`。
- 影响：B 的 `frozen_config.json` 中 `code_files_sha256` 对应改造前的代码快照；此后若重算 `src3/*.py` 哈希将与 B 记录不同（性质同 D4）。B 未重跑、未改写任何结果文件。

## D12. 置换检验列号错误：实际置换了 inventory_start 而非 discount_rate（已修正并重跑探索性版本）

- 时间：C 四步评价结束、路线 A 第一步（C 判定与报告已写出，未改任何冻结文件）。
- 事实：`src3/run_experiments.py`（原第 122 行）写作 `disc = cfg["features"]["kernel_cols"][1]; col = int(disc)`。冻结配置的 `kernel_cols = [32, 33]`，而 `build_matrices` 的列名顺序为 31 list_price、32 discount_rate、33 inventory_start（脚本验证两列与原始列相关均为 1.0）。因此 B、C 的 `permutation_discount.{json,csv}` 以及 `20_multiseed.py`（原第 303 行）、`21_fixed_bandwidth.py`（原第 163 行）的置换，均在训练集块内置换了 `inventory_start`，不是协议/论文写的“标准化折扣列”。`observed_gain` 不受影响，零分布与 p 值的含义改变。
- 影响：B 与 C 的判定不受影响——两者的主判据均未通过（C 的 verdict 由 primary 决定；B 本就是 not_supported）。C 的 `decision.json` 中 item9 记 p=0.6418 未过、stability_pass=false；B 的表格中 item9 记 p=0.00498 通过。论文/报告中“置换检验表明变化依赖折扣–需求关系”的句子此前基于错误列，必须按修正后结果改写（B 原 `experiment_analysis.md` §5.3 的零分布数字保留为历史记录，另加更正注记）。
- 修正：`src3/run_experiments.py`、`experiments3/scripts/20_multiseed.py`、`experiments3/scripts/21_fixed_bandwidth.py` 三处改为按特征名取列 `col = names.index("discount_rate")`，并断言 `col == kernel_cols[0]`；置换 JSON 增加 `permuted_column = {"name": "discount_rate", "index": 32}`。
- 重跑（事后探索性，不改冻结文件）：新增 `experiments3/scripts/23_permutation_discount_rate_fixed.py`，按各自冻结协议（块内置换 `discount_rate`、200 次、原种子、原 NW/LL 带宽）对 B 与 C 各重跑一次，输出到新文件 `permutation_discount_rate_fixed.{json,csv}`（B 在 `experiments3/results/`，C 在 `experiments3/results/version_c/`）：
  - B（seed 20250601，33 条 4 折行）：观测增益 0.6228；零分布均值 −0.0611，95% 分位 0.2887，单侧 p=0.004975（与原 p 相同，零分布形状不同）。
  - C（seed 20260701，116 条 4 折行）：观测增益 0.2421；零分布均值 −0.0245，95% 分位 0.1539，单侧 p=0.004975（原错误列 p=0.6418）。
- 结论口径：修正列后 B、C 的折扣置换都显示观测 4 折增益不能由“打乱折扣–需求关系”复现，p≈0.005；C 的稳定性三项在修正后为 item7 失败、item8 通过、item9 通过（2/3，按 C 协议 stability 应为通过），但 C 的 primary（4 折相对改善 3.30% <8%，bootstrap CI 上界 +0.1493 >0）与非劣（内部 +0.0912、整体 +0.0816 未过）均失败，verdict 仍是 `not_supported`。冻结的 `decision.json`（C）与 B 的结果文件保持原样不改写；两者稳定性字段的旧值由本条更正说明覆盖。
- 代码哈希：`src3/*.py` 快照哈希由 C 冻结时的 `44357678…` 变为 `325238cf7265bbd5bab54e490d8d40f39b40c46bffc8ea50487cb5ca4743dd40`（`frozen_config.json` 与 `frozen_config_C.json` 中的 `code_files_sha256` 保持冻结时的旧值）。`20_multiseed.py`、`21_fixed_bandwidth.py` 已同步修正；10 种子与固定 h 复核的历史置换字段为旧列口径，未重跑，后续不再引用其 `perm_p` 数值。
