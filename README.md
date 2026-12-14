# 烘焙鲜品动态定价：第一次作业数据包

主题：基于强化学习的烘焙鲜品动态定价决策研究——考虑保质期与需求不确定性的降价清仓优化

本目录包含两次作业的完整可复现材料：两个真实数据源、一份校准仿真定价日志（20,160 行 × 38 列）、
第一次作业论文（`paper/`，9 页）与第二次作业论文（`paper2/`，14 页），以及全部代码、结果与校验文件。
第一次作业的数据字典、校验报告与插图保留；固定随机种子 20240301，重跑可逐列复现。

## 1. 目录结构

```
perishable_pricing/
├── data/
│   ├── raw/                       # 原始真实数据（未修改）
│   │   ├── french_bakery.csv      # 法国烘焙店交易日志 234,005 行
│   │   ├── store_daily.csv        # 德国两店"门店-SKU-日"面板 3,249 行
│   │   └── tree1.json, tree2.json # 来源仓库文件清单（溯源用）
│   └── processed/
│       ├── bakery_pricing_log.csv # 主数据集：20,160 行 × 38 列
│       ├── sim_params.json        # 仿真参数（可审计）
│       ├── sim_summary.json       # 生成汇总（全行与有效行两种分母）
│       ├── sim_validation.json    # 质量校验与生成器参数复现
│       ├── raw_profile.json       # 真实数据画像
│       ├── price_variation.json   # 价格变动检验（证明无法识别弹性）
│       ├── review_check.json      # 审阅意见的逐条复核输出
│       ├── refs_meta.json         # 参考文献元数据核验
│       └── tables/
│           ├── data_dictionary.csv # 37 行字段字典（含用途列）
│           ├── sku_summary.csv     # 分 SKU 描述统计
│           └── slot_profile.csv    # 分时段折扣与销量
├── figures/
│   ├── fig_main.png               # 第一次作业图 1：(a) 时段校准 (b) 价格—需求弹性
│   ├── fig2_pred.png              # 第二次作业图 1：(a) 四种模型 MAE (b) 样本规模
│   ├── fig2_sku.png               # 第二次作业图 2：分 SKU 误差
│   └── fig2_pricing.png           # 第二次作业图 3：九种策略利润
├── paper/
│   ├── main.tex                   # LaTeX 源文件（ctexart，单栏）
│   ├── main.pdf                   # 编译结果，9 页
│   └── main.log                   # 编译日志
├── paper2/                        # 第二次作业：局部化需求估计与定价回放（14 页）
│   ├── main.tex / main.pdf        # 论文源码与编译结果
│   ├── tab_all.tex                # 27 组配置的验证/测试 MAE
│   └── tab_rules.tex              # 时段与库存分档折扣规则
├── src2/                          # 第二次作业代码：数据、四个模型、主实验、九策略回放、作图
├── experiments2/                  # 第二次作业结果 CSV/JSON、图数据与 changes.md
├── tests/                         # 10 项回归测试
├── scripts/
│   ├── 01_inspect_raw.py          # 原始数据结构检查
│   ├── 02_profile_raw.py          # 真实数据画像
│   ├── 03_crossref_check.py       # Crossref 文献核验（网络受限时失败）
│   ├── 03b_crossref.ps1           # Crossref 备用脚本（429 限流）
│   ├── 03c_openalex.ps1           # OpenAlex 文献核验（可用）
│   ├── 03d_refs_meta.ps1          # DOI 元数据回查
│   ├── 03e_refs_openalex.ps1      # OpenAlex 批量回查（400，未采用）
│   ├── 04_price_variation.py      # 价格变动检验
│   ├── 05_simulate.py             # 仿真数据生成器
│   ├── 06_validate_sim.py         # 数据质量与统计校验
│   ├── 07_figures.py              # 论文插图
│   └── 08_review_check.py         # 审阅意见关键论断的复核脚本
└── README.md
```

## 2. 真实数据来源

| 数据集 | 内容 | 规模 | 来源 |
|---|---|---|---|
| 法国烘焙店交易日志 | 逐笔交易：时间戳、商品、数量、单价 | 234,005 行 / 136,451 单 / 149 SKU / 600 天 | Kaggle *French Bakery Daily Sales*（matthieugimbert），GitHub 镜像 `letyrsl/bakery-sales-analysis` |
| 德国双店日报面板 | 门店×SKU×日：销量、报废量、单价 | 3,249 行 / 5 SKU / 2 店 / 359 天 | GitHub `suraj5424/Bakery-Sales-Analysis-Dashboard-and-Prediction` |

下载地址（2026-11-30 核验可访问）：

- https://raw.githubusercontent.com/letyrsl/bakery-sales-analysis/main/bakery-sales-dataset.csv
- https://raw.githubusercontent.com/suraj5424/Bakery-Sales-Analysis-Dashboard-and-Prediction/main/data.csv

许可：两个来源仓库均为 **MIT License**（分别署名 Letícia da Rosa 2024、suraj5424 2024），
允许课程使用与再分发；数据本身是否另有原始出处条款仍需回到 Kaggle 页面核对。
原始文件已原样保存在 `data/raw/`，未做任何改写。

## 3. 为什么需要仿真数据

真实数据能刻画"卖了多少"，但不能回答"如果降价会卖多少"：

- 47.65% 的 SKU 只有一个价格点；头部 SKU 价格变异系数 3.0%–5.1%；
- 传统法棍分时均价从 7 时 1.242 欧元降至 20 时 1.200 欧元，全天价差仅 3.4%；
- 两个数据集都没有库存、剩余保质期、折扣标记；
- 没有反事实，价格由店长内生决定。

因此采用"真实数据校准形态、仿真数据承载决策"的路线。仿真参数全部写在
`data/processed/sim_params.json`，可逐项审计。

## 4. 主数据集

`data/processed/bakery_pricing_log.csv`（UTF-8 BOM，Excel 可直接打开）

- 规模：20,160 行 × 38 列 = 2 店 × 8 SKU × 180 天 × 7 时段
- 日期：2024-03-01 至 2024-08-27
- 划分：train 13,440 行（前 120 天）/ val 3,360 行 / test 3,360 行
- 有效决策行 16,491（81.8%），其余为无可售库存的占位行
- 每个"门店-SKU-日"组合恰好 7 行，无缺失、无重复主键

关键校验（详见 `sim_validation.json`）：

| 项目 | 结果 |
|---|---|
| 账实差异（上架 − 售出 − 报废） | 0 |
| 上架 / 售出 / 报废 | 100,603 / 90,087 / 10,516 件 |
| 报废率 | 10.45%（真实面板 13.03%） |
| 收入 / 利润 / 毛利率 | 824,227 元 / 443,866 元 / 53.85% |
| 售罄率 / 需求截断率 / 服务水平 | 8.94% / 6.88% / 92.93% |
| 时段份额相关系数（对真实） | 0.991 |
| 生成器价格系数（log1p 潜在需求） | −1.574（设计真值 −1.769） |
| 同设计用实际销量 | −1.332（缺货截断导致低估 15.4%） |

字段释义见 `data/processed/tables/data_dictionary.csv`（含"用途"列；
`demand_mean_latent`、`demand_realized`、`lost_sales` 明确标注禁止作为状态特征）。

## 5. 复现步骤

环境：Windows，Python ≥ 3.12（已在 3.12.13 验证），TeX Live 2025（XeTeX），
pandas ≥ 3.1、numpy ≥ 2.5、matplotlib ≥ 3.11。

```powershell
# 在仓库根目录执行（perishable_pricing 的上一级）
python perishable_pricing/scripts/01_inspect_raw.py
python perishable_pricing/scripts/02_profile_raw.py
python perishable_pricing/scripts/04_price_variation.py
python perishable_pricing/scripts/05_simulate.py       # 生成主数据集
python perishable_pricing/scripts/06_validate_sim.py   # 质量校验
python perishable_pricing/scripts/07_figures.py        # 生成插图
python perishable_pricing/scripts/08_review_check.py   # 复核审阅意见

cd perishable_pricing/paper
xelatex main.tex
xelatex main.tex                                       # 第二遍解析交叉引用
```

仿真器使用固定种子 `20240301`，重复运行结果一致。若需重新下载真实数据，
使用第 2 节 URL，并保证文件名为 `french_bakery.csv` 与 `store_daily.csv`。

## 6. 论文

`paper/main.pdf`：9 页，单栏，XeLaTeX 编译。

- 第 1 节 应用场景（含三条边界：产量外生、无交叉替代、消费者短视）
- 第 2 节 建模与指标讨论（含 2.3 机器学习的作用与边界；2.1 写明利润与收入的等价性）
- 第 3 节 数据描述（真实数据、价格变动检验、仿真机制、质量校验）
- 第 4 节 拟用什么方法解决（基线、DQN/PPO/SAC、ESS、消融与鲁棒性）

## 7. 已知局限与下一版计划

本次提交（作业一）已修正的：汇总口径重复计入、`demand_forecast` 的未来信息回填、
毛利下限缺失、行为策略日志缺列、真实数据画像的三处口径。

仍未修正、列入第二次作业改版的：

1. **产量外生**：成本与折扣无关，利润与收入只差常数，因此"纯收入"不能作为消融项。
   改版方向是把投产量并入动作（库存—定价联合决策）。
2. **单批次库存**：剩余保质期由 (SKU, 时段) 决定，不是真正的状态变量；日内过期仅占报废 17%。
   改版方向是 06:00 / 14:00 两批出炉。
3. **需求预测仍以截断销量构造**：虽已消除未来信息，但在删失行仍系统性低估。
   改版方向是用 `units_sold + lost_sales` 或截断负二项模型。
4. **晚市份额依赖混合假设**：19—21 时段真实份额 0.41%，目标 7.35%，约 97% 来自均匀混合。
   论文已声明，敏感性实验（0.25/0.5/0.75）列入第 4.5 节。
5. 仿真未纳入竞品定价、消费者策略性等待、跨店库存调拨。
6. 测试集需求均值 4.51 低于训练集 5.01，源于 8 月季节性回落，是有意的分布漂移。

## 8. 第二次作业：局部化需求估计（新增）

第二次作业在不改动第一次作业任何文件的前提下新增：

- `paper2/main.tex` / `paper2/main.pdf`：14 页、单栏、六个 Section（引言、问题描述与评价指标、需求估计方法、定价回放与策略设计、数值实验与结果分析、结论）加附录
- `src2/data.py`：读取、有效行过滤、one-hot/标准化（只在训练集拟合）、切分
- `src2/models.py`：分割估计、核估计、KNN、LightGBM 四个统一接口
- `src2/run_experiments.py`：主比较、参数敏感性、分组误差、样本规模、标签稳健性
- `src2/pricing.py`：九种策略的定价回放（行为、现状 8 折、库存分档规则、晚市护栏 + GBM/KNN、四种全天短视），同一库存、同一随机数、同一毛利约束
- `src2/figures.py`：论文插图
- `experiments2/`：全部结果 CSV/JSON、图数据与 `changes.md`
- `tests/test_pipeline.py`：10 项回归测试（样本行数、特征维度、回退、七时段完整性、回放库存一致、成本守恒）
- `reports/audit_report.md`、`reports/feature_audit.md`、`reports/research_design.md`：阶段 A/B 审查与设计

运行（在仓库根目录，脚本内部用绝对路径定位项目）：

```powershell
pip install -r requirements.txt
python src2/run_all.py
cd paper2; xelatex main.tex; xelatex main.tex
```

主要结果：全局 GBM 测试 MAE 2.399、WAPE 43.67%；KNN（26 维，k=50）2.455；核估计（h=0.6）2.499；分割估计 2.694。
30 天小样本时 KNN 2.571 低于 GBM 2.598，但只适用于同门店同 SKU。按营业日配对 bootstrap，GBM−KNN 的 MAE 差
−0.059，95% 区间 [−0.121, 0.008] 跨 0，不能宣称显著。

定价回放覆盖测试期 3,360 个时段、总上架 15,201 件，九种策略的隐含总成本守恒为 57,434.4 元。累计利润为：
库存分档规则 71,353.4 > 晚市护栏+GBM 69,731.9 > 现状 8 折 69,559.6 > 晚市护栏+KNN 68,573.0 >
日志行为 67,118.9 > 全天短视 KNN 66,646.8 > 全天短视分割 62,373.2 > 全天短视 GBM 61,756.5 >
全天短视核估计 61,543.0。四种全天短视均低于行为与现状；加入原价护栏后 GBM 反超 KNN；
按晚市剩余库存率分档的清仓规则取得最高利润，并把报废率从 19.12% 降到 16.03%。

本 README 已于 2026-12-14 按 `paper2/main.pdf` 校准，论文 PDF 为最终口径；历史轮次的新旧值对照见
`experiments2/changes.md`，旧文件在 `experiments2/archive/`。

注意：GitHub 仓库的 `paper/main.tex` 比本地副本新（作者已补“三个要素”并复算正文数字），
第二次作业以仓库版本为基线，未覆盖任何第一次作业文件。
