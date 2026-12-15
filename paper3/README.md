# paper3

第三次作业论文，围绕作业题目「寻找核方法的变形，以处理所提供数据」组织；主结论仍按阶段 4 冻结为 `not_supported`，未修改冻结配置、模型、参数、实验数据、评价指标与主判定。前两次作业压缩为第 1.3 节一段回顾；变形筛选、算法三要素、冻结评价、十种子与版本 C 复核、经营规则是论文主体。十种子复核与版本 C 均不改变 B 的冻结判定。

## 文件

| 文件 | 内容 |
|---|---|
| `main.tex` | 五节结构：应用场景与问题需求；评价指标与算法选择；算法设计；实验结果与业务讨论；结论 |
| `main.pdf` | XeLaTeX 编译，单栏，15 页（课程要求不超过 15 页） |
| `figures/fig3_selection.png` | 图 1：验证集带宽选择（边界/整体 MAE） |
| `figures/fig3_bins.png` | 图 2：测试集分折扣档 MAE |
| `figures/fig3_bootstrap.png` | 图 3：4 折与边界的按日聚类 bootstrap 分布 |
| `figures/fig3_multiseed.png` | 图 4：十种子复核的池化效应与逐种子相对改善 |
| `figures/fig_bin_metrics.csv` | 图 2 的逐档 MAE 与样本数 |
| `make_figures.py` | 只读 `experiments3/results/` 与其子目录生成上述四张图，不重新拟合 |

第 1.4 节的四层系统框架以文字表述，不再单独绘图；四层各自的已具备与待补内容在该节列明。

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
- 同带宽、A/B 双种子归因对照：`same_bandwidth_ab.csv`（探索性补充，不改变主判定）
- 十种子复核：`multiseed/summary.csv`、`multiseed/fixed_h/summary_fixed_h.csv`、`multiseed/fixed_h/pooled_by_h.csv`（事后探索性）
- 版本 C 复制：`version_c/main_results.csv`、`version_c/decision.json`、`version_c/c_acceptance_gates.json`、`version_c/permutation_discount_rate_fixed.json`
- 变形候选：`*_pilot.csv`、`isotonic_pilot.json`、`reports3/research_problem_validation.md` 第 6--7 节

前两次作业的数字来自第一次作业的 `paper/main.pdf` 与第二次作业的 `paper2/main.pdf`；论文只保留与本次研究动机直接相关的 MAE、bootstrap 区间和回放利润。

完整分析见 `reports3/experiment_analysis.md`，十种子、版本 C 与置换列修正见其第 13--15 节；协议见 `reports3/multiseed_protocol.md`、`reports3/version_c_protocol.md`；偏差记录见 `reports3/deviations.md`（D13--D15）；本轮改动见 `paper3/revision_notes.md`。
