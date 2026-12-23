> **增量修订说明**：原始模型及冻结结果保持不变；新增复算脚本和输出均使用独立文件名，详见根目录 `README_本次修订与提交.md`。第四次论文图2当前引用 `fig_pareto_incremental.png`，下文原图/旧评分口径属于保留的历史实验说明。

# experiments4/results：A4 冻结结果

本目录保存第四次作业的全部冻结结果。测试集只在 `src4/evaluation.py` 中评价一次；`frozen_config.json` 的 `test_evaluated` 已为 `true`，正常复现会拒绝第二次读取。除机械性重跑外，不应使用 `--force`，更不能用测试集回调 `lam`、带宽或特征。

## 冻结配置

- 创建时间：`2026-12-18T23:44:52+08:00`；测试评价时间：`2026-12-19T00:08:25+08:00`。
- 随机种子：`20261218`；bootstrap 1,000 次。
- 主标签：`demand_realized`；辅助标签：`units_sold`。
- 切分：train 120 天（11,061 行）、val 30 天（2,725 行）、test 30 天（2,705 行）。
- A 数据 SHA256：`bb8155cacf405b994b154467d1598622189bdfb7ffb45763ae0eadf31659f0b2`。
- B 数据 SHA256：`b57ae2ad4eb69770a82233da90c9b356de8f23d95b602d846d78c1d581df0e52`。
- 选中配置：GAM-Poisson，`lam=100`，无张量交互，`n_splines=(8,10,8,10)`；NW `h=0.6`；LL `h=0.8`；LightGBM 201 轮。
- 交互规则：折扣 × 库存的张量项只有在验证 MAE 改善至少 1% 时才保留；加性 2.4275、交互 2.4278，未保留。

## 文件

| 文件 | 内容 |
|---|---|
| `frozen_config.json` | 数据/代码哈希、切分、选参网格、最终配置、一次性评价标记 |
| `selection_candidates.csv` | 验证集全部候选的 MAE、RMSE、WAPE、Bias、R²、4 折/边界 MAE 与耗时 |
| `gam_summary.json` | GAM 的 EDF、AIC、deviance、pseudo-R²、各项 EDF |
| `test_metrics.csv` | 五个模型在测试集上的总体指标 |
| `test_by_discount.csv` | 按折扣档的 MAE 与偏差 |
| `test_predictions.csv` | 2,705 行逐点预测（宽表，`pred_<模型>`） |
| `bootstrap_deltas.csv` | GAM 相对 OLS/NW/LL/LightGBM 的按日 cluster bootstrap（全样本、4 折、边界） |
| `external_B_metrics.csv` | A 训练、B 测试的外部种子检查 |
| `units_sold_metrics.csv` | `units_sold` 辅助标签的 GAM 指标与未截断子集 |
| `partial_effects.csv` | 折扣、库存、保质期、预测、时段、SKU 等偏效应及 95% 带 |
| `kernel_diag_nw.csv`、`kernel_diag_ll.csv` | NW/LL 的逐点 ESS 与最大权重 |
| `test_manifest.json` | 测试评价的文件清单与哈希 |
| `figure_geometry.json` | 两张图的版式测量结果 |
| `pareto_metrics.csv` | 五个模型自身指标的按日聚类 95% 区间、有效自由度当量与可读性记分（事后，见下） |
| `pareto_frontier.csv` | 五组目标组合下的非支配集与 GAM 是否在前沿（事后） |
| `interpretability_scorecard.csv` | 四条可读性判据 × 五个模型的判定结果与逐格依据（事后） |
| `ess_by_discount.csv` | NW/LL 在测试集各折扣档的 ESS 均值、最小值、ESS<10 行数与最大权重（事后） |
| `gam_replay_results.csv` | 30 天成本守恒定价回放的七种策略结果（事后，不参与判定） |

## 冻结之后追加的事后分析

以下文件都在冻结测试评价（2026-12-19T00:08:25）之后生成，只读冻结结果或按冻结配置重新拟合，**不修改 `frozen_config.json` 与任何 `test_*.csv`，也不参与任何判定**：

- `pareto_metrics.csv` / `pareto_frontier.csv` / `interpretability_scorecard.csv` / `ess_by_discount.csv` 由 `src4/make_pareto.py` 生成，用于论文 4.4 节的泛化与可解释性联合比较以及 ESS 分档表。气泡图使用的“有效自由度当量”口径各不相同（OLS 27 个系数、GAM 总 EDF 31.7、NW/LL 逐点 ESS 均值 132.6 与 155.5、LightGBM 201×31 叶的上界 6,231），不能读成复杂度排序。
- `interpretability_scorecard.csv` 的四条判据是本文自定口径，不是经过验证的可解释性量表：按模型形式判定，每格记录支持它的文件或字段。记分为 GAM 4/4、OLS 4/4、NW 0/4、LL 0/4、LightGBM 0/4；C1、C3、C4 对加性模型天然成立，树模型与核方法可用 SHAP/PDP 等事后工具得到近似效应，但这些工具不在冻结流程内。
- `gam_replay_results.csv` 由 `src4/replay_gam.py` 生成，用于论文 4.7 节。该脚本的模型参数为硬编码，与 `frozen_config.json` 的 `selected` 一致但未从该文件读取；“晚市护栏”策略形式是在看到预测结果之后提出的，因此回放结论只能作为下一步预注册的候选。回放中作业二的分档规则（71,353.4 元）仍高于晚市护栏 + GAM（71,037.2 元）。

## 复现守卫的已知限制

`src4/protocol.py` 的 `code_sha256()` 只覆盖 `data.py` 与 `models.py`，并对工作区字节求哈希。在 `core.autocrlf=true` 的检出上会得到与冻结值不同的哈希，`evaluation.py` 会误报“代码已变”并拒绝运行；冻结值 `570a0795…` 等于把两个文件统一为 LF 之后的哈希。本次未改动该函数，以免影响已冻结的守卫行为；如需在换行符设置不同的机器上复现，应先对该函数做 `\r\n → \n` 归一化。

## 主要测试结果

| 模型 | MAE | RMSE | R² | 偏差 | 4 折 MAE | 边界 MAE |
|---|---:|---:|---:|---:|---:|---:|
| OLS | 2.5879 | 4.0864 | 0.549 | +0.117 | 11.670 | 7.387 |
| NW | 2.4990 | 3.7999 | 0.610 | +0.288 | 10.306 | 6.642 |
| LL | 2.4921 | 3.7698 | 0.616 | +0.429 | 9.976 | 6.928 |
| GAM | 2.2828 | 3.3318 | 0.700 | +0.276 | 8.259 | 5.752 |
| LightGBM | 2.2790 | 3.5615 | 0.657 | −0.311 | 8.347 | 5.495 |

4 折只有 33 行、23 个营业日；GAM 与 LightGBM 的 4 折 MAE 差为 −0.088，按日 bootstrap 95% 区间为 [−2.895, +2.794]，跨 0，不能称为显著改善。GAM 的 4 折偏差为 +1.65，LightGBM 为 −4.97，方向差异比总体 MAE 更值得讨论。GAM 的总 EDF 为 31.7，AIC 为 53,790.17。

外部 B 检查：GAM MAE 2.3316、LightGBM 2.3043、OLS 2.6159；4 折 GAM 11.0919、LightGBM 11.9901。辅助 `units_sold`：GAM MAE 2.0731，未截断子集 2.0487。销量误差更低主要来自库存截断，不应解读为销量模型更好。

## 复现

```powershell
python -m src4.selection
python -m src4.evaluation
python -m src4.make_figures
python -m src4.make_pareto
```

`selection.py` 只使用训练/验证集；`evaluation.py` 检测到 `test_evaluated=true` 时会拒绝第二次读取，这是有意设计。若要机械复现，需在确认配置未变的前提下使用 `--force`，并把新结果与现有文件对照，而不是覆盖后重新选参。
