# experiments3：阶段 2 审计与试点

本目录只包含第三次作业新增文件，不修改 `experiments2/`。

## 脚本

| 脚本 | 作用 |
|---|---|
| `scripts/01_audit_density.py` | 折扣/块样本计数、固定 NW 的 ESS、权重集中度、分档误差 |
| `scripts/pilots/02_adaptive_bandwidth.py` | 逐点 kNN 距离带宽（floor/clip），负对照 |
| `scripts/pilots/03_local_linear.py` | 局部线性核 h=0.4–1.5 |
| `scripts/pilots/04_local_quadratic.py` | 局部二次核 |
| `scripts/pilots/05_partially_linear.py` | 块截距 + 全局斜率的部分线性核 |
| `scripts/pilots/06_isotonic.py` | 七档保序核 |

运行（仓库根目录）：

```powershell
python experiments3/scripts/01_audit_density.py
python experiments3/scripts/pilots/02_adaptive_bandwidth.py
python experiments3/scripts/pilots/03_local_linear.py
python experiments3/scripts/pilots/04_local_quadratic.py
python experiments3/scripts/pilots/05_partially_linear.py
python experiments3/scripts/pilots/06_isotonic.py
```

所有脚本只读 `data/processed/bakery_pricing_log.csv`，输出写入 `experiments3/results/`。

## 结果

| 文件 | 内容 |
|---|---|
| `results/audit_summary.json` | 行数、折扣分布、ESS、分档误差、块支持摘要 |
| `results/bandwidth_grid.csv` | NW h=0.4–1.5 的 MAE/ESS |
| `results/block_support.csv` | 339 个 SKU×时段×折扣单元的样本数 |
| `results/test_ess.csv` | 2,705 个测试点的 ESS、权重、误差 |
| `results/adaptive_pilot*.csv/json` | 逐点自适应带宽试点 |
| `results/local_linear_*.csv/json` | 局部线性核试点与 bootstrap |
| `results/local_quadratic_pilot.csv` | 局部二次核试点 |
| `results/partially_linear_*.csv/json` | 部分线性核试点（负结果） |
| `results/isotonic_pilot*.json/csv` | 保序核试点（负结果） |

阶段 2 的解释见 `reports3/research_problem_validation.md`。试点结果只用于方向判断，不是最终实验。
