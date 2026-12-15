# paper3

第三次作业论文，阶段 5 已完成初稿。主结论按阶段 4 冻结为 `not_supported`，论文如实报告负结果；未修改模型、参数或 B 的冻结结果，也未重跑 B 测试集。第 4.6 节补充了主判定之后的事后探索性复核（10 个独立种子的复制与固定 $h=1.2$ 重跑），它不改变 B 的冻结判定；第 4.7 节补充版本 C（修复 SKU 覆盖缺陷后的预注册复制：4 折测试行 116 条、8/8 SKU 可评价、选 $h=1.5$，判定仍为 `not_supported`）与 D12 置换列更正（原实现误置换了 `inventory_start`，按折扣列重跑后 B、C 的置换 $p$ 均为 0.005）。全文 15 页（课程要求 ≤15 页）。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 五节结构：应用场景与核方法需求；指标与为什么用核方法；算法三要素；实验结果与讨论；结论 |
| `main.pdf` | XeLaTeX 编译，单栏，15 页（课程要求 ≤15 页） |
| `figures/fig3_selection.png` | 验证集带宽选择（边界/整体 MAE） |
| `figures/fig3_bins.png` | 测试集分折扣档 MAE |
| `figures/fig3_bootstrap.png` | 4 折与边界的按日聚类 bootstrap 分布 |
| `figures/fig3_multiseed.png` | 事后多种子复核：按带宽池化的 4 折效应（a）与逐种子相对改善（b） |
| `figures/fig_bin_metrics.csv` | 图 2 的逐档 MAE 与样本数 |
| `make_figures.py` | 只读 `experiments3/results/` 生成上述图，不重新拟合 |

## 编译

在仓库根目录或 `paper3/` 下运行两次（第二次解析交叉引用）：

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

本机 TeX Live 路径为 `D:\texlive\texlive\2025\bin\windows\xelatex.exe`。

## 数据来源

论文中所有数字来自 `experiments3/results/`：

- 主结果：`main_results.csv`
- 验证集选参：`selection.csv`
- bootstrap：`bootstrap_a04.json`、`bootstrap_boundary.json`
- 稳定性：`stability_h.csv`、`sku_loo.csv`、`permutation_discount.json`
- 判定：`decision.json`
- 事后带宽诊断：`posthoc_bandwidth.csv`（论文明确标为探索性）
- 事后多种子复核：`multiseed/summary.csv`、`multiseed/pass_rate.json`、`multiseed/pooled_all/pooled.json`
- 事后固定带宽重跑：`multiseed/fixed_h/summary_fixed_h.csv`、`multiseed/fixed_h/pooled_by_h.csv`
- 版本 C（第 4.7 节）：`version_c/main_results.csv`、`version_c/selection.csv`、`version_c/bootstrap_a04.json`、`version_c/bootstrap_boundary.json`、`version_c/decision.json`、`version_c/permutation_discount_rate_fixed.json`
- D12 修正列后的 B 折扣置换：`permutation_discount_rate_fixed.json`（探索性；原 `permutation_discount.json` 为错误列的历史记录）

完整分析见 `reports3/experiment_analysis.md`；事后复核见 `reports3/multiseed_protocol.md` 与 `reports3/fixed_h_diagnostic.md`；版本 C 见 `reports3/version_c_protocol.md` 与 `reports3/dataset_c_design.md`；偏差记录见 `reports3/deviations.md`（含 D12）。
