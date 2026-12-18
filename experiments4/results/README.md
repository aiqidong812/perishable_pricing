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
```

`selection.py` 只使用训练/验证集；`evaluation.py` 检测到 `test_evaluated=true` 时会拒绝第二次读取，这是有意设计。若要机械复现，需在确认配置未变的前提下使用 `--force`，并把新结果与现有文件对照，而不是覆盖后重新选参。
