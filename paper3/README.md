# paper3

第三次作业论文，阶段 5 已完成初稿。主结论按阶段 4 冻结为 `not_supported`，论文如实报告负结果；未修改模型、参数或实验结果，也未重跑 B 测试集。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 五节结构：应用场景与核方法需求；指标与为什么用核方法；算法三要素；实验结果与讨论；结论 |
| `main.pdf` | XeLaTeX 编译，单栏，11 页（课程要求 ≤15 页） |
| `figures/fig3_selection.png` | 验证集带宽选择（边界/整体 MAE） |
| `figures/fig3_bins.png` | 测试集分折扣档 MAE |
| `figures/fig3_bootstrap.png` | 4 折与边界的按日聚类 bootstrap 分布 |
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

完整分析见 `reports3/experiment_analysis.md`；偏差记录见 `reports3/deviations.md`。
