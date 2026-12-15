# experiments3：审计、试点与阶段 4 正式实验

本目录只包含第三次作业新增文件，不修改 `experiments2/`。

## 脚本

| 脚本 | 作用 |
|---|---|
| `scripts/01_audit_density.py` | 折扣/块样本计数、固定 NW 的 ESS、权重集中度、分档误差 |
| `scripts/10_validate_replication.py` | 生成 B 的十项质量校验与 `split_manifest.json` |
| `scripts/11_test_diagnostics.py` | 由冻结预测生成分档 ESS、逐日 4 折误差、ESS-误差相关 |
| `scripts/12_posthoc_bandwidth.py` | 事后带宽诊断（探索性，不参与判定） |
| `scripts/13_rebuild_bootstrap.py` | 由冻结预测确定性重建 bootstrap JSON/CSV（测试副作用修复） |
| `scripts/pilots/02_adaptive_bandwidth.py` | 逐点 kNN 距离带宽（floor/clip），负对照 |
| `scripts/pilots/03_local_linear.py` | 局部线性核 h=0.4–1.5（探索性） |
| `scripts/pilots/04_local_quadratic.py` | 局部二次核（探索性） |
| `scripts/pilots/05_partially_linear.py` | 块截距 + 全局斜率的部分线性核（探索性） |
| `scripts/pilots/06_isotonic.py` | 七档保序核（探索性） |
| `scripts/14_same_bandwidth_ab.py` | 同带宽 NW/LL 归因对照，A/B 双种子（探索性，不参与判定） |
| `scripts/20_multiseed.py` | 10 个种子各自独立重走冻结流程（事后探索性） |
| `scripts/21_fixed_bandwidth.py` | 固定 $h=1.2$ 重跑与按带宽池化（事后探索性） |
| `scripts/22_c_acceptance_gates.py` | 版本 C 打开测试前的 G1--G5 验收 |
| `scripts/23_permutation_discount_rate_fixed.py` | 按特征名置换折扣率，B/C 各重跑 200 次（D15） |

正式实验代码在 `src3/`：

```powershell
python src3/simulate_replication.py          # 生成 B（固定种子 20250601）
python experiments3/scripts/10_validate_replication.py
python src3/select_bandwidth.py              # 只用 B train/val 选 h 并冻结
python src3/run_experiments.py --stage test
python src3/run_experiments.py --stage stability
python src3/run_experiments.py --stage permutation
python src3/run_experiments.py --stage decision
python src3/run_experiments.py --stage drift          # 打印冻结与当前代码哈希对照（记录用）
python experiments3/scripts/14_same_bandwidth_ab.py   # 探索性归因补充，不写冻结结果

# 版本 C（独立目录，不覆盖 B 的任何冻结结果）
python src3/simulate_c.py
python experiments3/scripts/22_c_acceptance_gates.py
python src3/select_bandwidth.py --version C
python src3/run_experiments.py --stage all --version C
python src3/run_experiments.py --stage decision --version C

# 事后多种子复核与固定带宽诊断（探索性）
python src3/simulate_multiseed.py
python experiments3/scripts/20_multiseed.py
python experiments3/scripts/21_fixed_bandwidth.py
python experiments3/scripts/23_permutation_discount_rate_fixed.py
python -m unittest discover -s tests
```

## 阶段 4 结果

| 文件 | 内容 |
|---|---|
| `results/frozen_config.json` | B SHA256、NW h=0.6、LL h=1.2、λ、阈值、代码哈希 |
| `results/split_manifest.json` | 三个切分的日期范围、行数、有效行数 |
| `results/replication_validation.json` | A/B 对照与十项校验（全部通过） |
| `results/selection.csv` | 验证集上的 NW 与 LL h 网格 |
| `results/main_results.csv` | B 测试集 NW/LL 主指标 |
| `results/test_predictions.csv` | 2,720 行逐点预测、ESS、回退 |
| `results/bootstrap_a04.json` | 4 折合并行按日 bootstrap |
| `results/bootstrap_boundary.json` | 边界（a≤0.5）合并行按日 bootstrap |
| `results/stability_h.csv` | LL h=0.96/1.2/1.44 |
| `results/sku_loo.csv` | 分 SKU 剔除式稳健性检查（不重训模型，只剔除相应预测行） |
| `results/permutation_discount.{json,csv}` | 折扣率列置换 200 次零分布（$p$ 分辨率下限 1/201；D10 修正后重跑） |
| `results/negative_controls.csv` | 自适应带宽与分块 LOO 负对照 |
| `results/posthoc_bandwidth.csv` | 事后带宽诊断（探索性） |
| `results/decision.json` | 冻结判定：`not_supported` |
| `results/same_bandwidth_ab.csv` | 同带宽归因对照，A/B 双种子（探索性，不参与判定） |
| `results/test_diagnostics.json` | 分档 ESS、逐日 4 折误差、ESS-误差相关 |
| `results/permutation_discount_rate_fixed.{json,csv}` | 按特征名置换折扣率的 B 侧复核（D15） |
| `results/multiseed/` | 10 种子逐种子结果、固定带宽重跑、按带宽池化；协议见 `reports3/multiseed_protocol.md` |
| `results/version_c/` | 版本 C 的冻结配置、一次性结果、判定与验收门；协议见 `reports3/version_c_protocol.md` |

阶段 2 的探索见 `reports3/research_problem_validation.md`；阶段 4 的完整分析见 `reports3/experiment_analysis.md`；十种子复核、版本 C 与置换列同步修正见该文件第 13--15 节。试点结果只用于方向判断，不是最终实验；`results/multiseed/` 与 `results/version_c/` 均不改变 B 的冻结判定。
