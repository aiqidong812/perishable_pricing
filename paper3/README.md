# paper3

第三次作业论文，已按“业务系统分析”重构；主结论仍按阶段 4 冻结为 `not_supported`，未修改模型、参数、实验数据或评价指标，也未重跑 B 测试集。前两次作业压缩为第 1.2 节的两段项目回顾；本次算法与实验仍是论文主体。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 五节结构：应用场景与问题需求；评价指标与算法选择；算法设计；实验结果与业务讨论；总结与展望 |
| `main.pdf` | XeLaTeX 编译，单栏，15 页（课程要求不超过 15 页） |
| `figures/fig3_selection.png` | 图 2：验证集带宽选择（边界/整体 MAE） |
| `figures/fig3_bins.png` | 图 3：测试集分折扣档 MAE |
| `figures/fig3_bootstrap.png` | 图 4：4 折与边界的按日聚类 bootstrap 分布 |
| `figures/fig_bin_metrics.csv` | 图 3 的逐档 MAE 与样本数 |
| `make_figures.py` | 只读 `experiments3/results/` 生成上述三张实验图，不重新拟合 |

论文中的图 1 是四层动态定价系统框架，直接在 `main.tex` 中用 TikZ 绘制；实线框和蓝色文字表示已有实现或实验，橙色文字表示本次暴露的缺口，虚线框表示未来规划。它不是已部署系统的架构图。

## 编译

在仓库根目录或 `paper3/` 下运行两次（第二次解析交叉引用）：

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

本机 TeX Live 路径为 `D:\texlive\texlive\2025\bin\windows\xelatex.exe`。

## 数据来源

论文中所有实验数字来自 `experiments3/results/`：

- 主结果：`main_results.csv`
- 验证集选参：`selection.csv`
- bootstrap：`bootstrap_a04.json`、`bootstrap_boundary.json`
- 稳定性：`stability_h.csv`、`sku_loo.csv`、`permutation_discount.json`
- 判定：`decision.json`
- 事后带宽诊断：`posthoc_bandwidth.csv`（论文明确标为探索性）

前两次作业的数字来自第一次作业的 `paper/main.pdf` 与第二次作业的 `perishable_pricing/paper2/main.pdf`（本地副本）；论文只保留与本次研究动机直接相关的 GBM/KNN/NW/分割 MAE、bootstrap 区间和回放利润。

完整分析见 `reports3/experiment_analysis.md`；偏差记录见 `reports3/deviations.md`。多种子随机稳健性结果由项目另一成员执行，截至本文定稿尚未返回，论文没有写入任何多种子结论。
