# 烘焙鲜品动态定价：四次作业的完整项目

> **最终整合版（第四次作业）**：最新论文源文件为 `paper4/main.tex`，请先阅读 [本次修订与提交说明](README_本次修订与提交.md)。正式提交稿为 `paper4/main.pdf`（15 页，含审计整合），旧稿见 Git 历史。

主题：从真实数据校准的需求与库存仿真，到局部化需求估计、核方法变形、广义可加模型与动态定价决策评价

本仓库包含四次课程作业的可复现材料：两个真实数据源、校准仿真定价日志（20,160 行 × 38 列）及其同生成器换种子的确认数据 B、十种子复核数据与版本 C 数据、四次作业各自的代码/实验/论文，以及数据字典与校验报告。当前分支 `assignment4` 的第四次作业论文源文件为 `paper4/main.tex`（单栏、XeLaTeX，需编译并核对15页上限），主题为「可解释的局部化需求响应：广义可加模型在烘焙鲜品动态定价中的检验」；第三次作业论文 `paper3/main.pdf`（15 页）与前两次作业成果保留不动。固定随机种子 20240301（A）/ 20250601（B）/ 20260701（C），第四次作业的选参与 bootstrap 种子为 20261218，OPE 探索率日志另用 20250601–20250610 与 90001–90200，重跑可逐列复现。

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
│       ├── multiseed/            # 10 个同构种子的经营日志（20250601--20250610）
│       ├── version_c/            # 版本 C 日志（种子 20260701，50 天测试期）
│       └── tables/
│           ├── data_dictionary.csv # 37 行字段字典（含用途列）
│           ├── sku_summary.csv     # 分 SKU 描述统计
│           └── slot_profile.csv    # 分时段折扣与销量
├── figures/
│   └── fig_main.png               # 图 1：(a) 时段校准 (b) 价格—需求弹性
├── paper/
│   ├── main.tex                   # LaTeX 源文件（ctexart，单栏）
│   ├── main.pdf                   # 编译结果，9 页
│   └── main.log                   # 编译日志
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
├── src2/ experiments2/ paper2/   # 第二次作业：局部化需求估计与定价回放
├── src3/                         # 第三次作业：核方法实现与冻结评价流程（src3/ope/ 为 Kernel FQE 评估模块）
├── experiments3/
│   ├── scripts/                  # 审计、试点、诊断与归因补充脚本
│   └── results/                  # 冻结配置、逐点预测、bootstrap、判定、multiseed/、version_c/ 与 ope/（Kernel FQE 结果）
├── data/ope_experiments/         # 探索率受控日志（ε=0.15/0.30/0.50 × 10 种子）、清单与 CRN 检查
├── paper3/                       # 第三次作业论文（main.tex / main.pdf / 图）
├── src4/                         # 第四次作业：GAM 需求模型、验证选参、一次性测试评价与多目标比较
├── experiments4/results/         # 第四次作业的冻结结果与冻结后追加的事后分析
├── paper4/                       # 第四次作业论文（main.tex / 原稿备份 / 图表）
├── reports3/                     # 实验协议、偏差记录、分析与研究问题验证（reports3/ope/ 为 OPE 审计、协议与分析）
├── tests/                        # 核实现、无泄漏、bootstrap 与一致性测试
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

第三次作业的运行入口与依赖见 `experiments3/README.md`（Python 3.11+、numpy、pandas、scipy、scikit-learn、matplotlib；TeX Live 2025 XeLaTeX）。确认数据 B 由 `src3/simulate_replication.py` 以种子 20250601 生成，与 A 的生成器差异见 `reports3/replication_sim_diff.md`（UTF-16）；10 种子数据由 `src3/simulate_multiseed.py` 生成，版本 C 由 `src3/simulate_c.py` 生成，协议见 `reports3/multiseed_protocol.md` 与 `reports3/version_c_protocol.md`。测试用 `python -m unittest discover -s tests`。OPE（Kernel FQE）部分的数据、选参、估计与图表由 `scripts/ope_generate_data.py`、`scripts/ope_run_experiments.py`、`scripts/ope_analyze_results.py` 生成，说明见 `reports3/ope/protocol.md` 与 `reports3/ope/change_log.md`。

第四次作业的运行入口与依赖见 `src4/README.md`（Python 3.12；numpy、pandas、scipy、scikit-learn、lightgbm、pygam==0.12.0、matplotlib；pyGAM 0.12.0 需要 numpy≥2.0、scipy≥1.16，不要退回 0.9.x）。在仓库根目录执行：

```powershell
python -m src4.selection       # 只读训练/验证集，冻结选参
python -m src4.evaluation      # 一次性测试评价（已评价过会拒绝再次读取测试集）
python -m src4.make_figures    # 论文图 1 与图 3
python -m src4.make_pareto     # 论文图 2（三个面板）与表 5、表 6、表 7（前沿、可读性判据、ESS 分档）
python -m src4.replay_gam      # 冻结之后的 30 天定价回放（事后探索性分析）
```

`evaluation.py` 在 `frozen_config.json` 的 `test_evaluated=true` 时会拒绝再次读取测试集；只有机械重跑才使用 `--force`，不得用它反复调参。当前配置已经完成一次测试评价，正常复现时应预期该保护触发。结果写入 `experiments4/results/`，字段说明见 `experiments4/results/README.md`。

## 6. 论文

四篇论文均为单栏 XeLaTeX 编译：

| 论文 | 页数 | 主题 |
|---|---|---|
| `paper/main.pdf` | 9 页 | 真实数据清洗、有限期决策建模与仿真日志质量校验 |
| `paper2/main.pdf` | 13 页 | 分割/核/KNN/LightGBM 对照与定价回放 |
| `paper3/main.pdf` | 15 页 | 稀疏价格动作下的动态定价策略价值评估：基于核岭回归的 Fitted Q Evaluation |
| `paper4/main.tex` / `paper4/main.pdf` | 15 页 | 可解释的局部化需求响应：广义可加模型在烘焙鲜品动态定价中的检验 |

第一次作业论文（`paper/main.pdf`）结构：

- 第 1 节 应用场景（含三条边界：产量外生、无交叉替代、消费者短视）
- 第 2 节 建模与指标讨论（含 2.3 机器学习的作用与边界；2.1 写明利润与收入的等价性）
- 第 3 节 数据描述（真实数据、价格变动检验、仿真机制、质量校验）
- 第 4 节 拟用什么方法解决（基线、DQN/PPO/SAC、ESS、消融与鲁棒性）

## 7. 第一次作业的已知局限

本次提交（作业一）已修正的：汇总口径重复计入、`demand_forecast` 的未来信息回填、
毛利下限缺失、行为策略日志缺列、真实数据画像的三处口径。

作业一当时记录的待办（后续作业的处理见第 8 节）：

1. **产量外生**：成本与折扣无关，利润与收入只差常数，因此"纯收入"不能作为消融项。
   改版方向是把投产量并入动作（库存—定价联合决策）。
2. **单批次库存**：剩余保质期由 (SKU, 时段) 决定，不是真正的状态变量；日内过期仅占报废 17%。
   改版方向是 06:00 / 14:00 两批出炉。
3. **需求预测仍以截断销量构造**：虽已消除未来信息，但在删失行仍系统性低估。
   改版方向是用 `units_sold + lost_sales` 或截断负二项模型。
4. **晚市份额依赖混合假设**：19—21 时段真实份额 0.41%，目标 7.35%，约 97% 来自均匀混合。
   论文已声明，敏感性实验（0.25/0.5/0.75）列入第 4.5 节。
5. 仿真未纳入竞品定价、消费者策略性等待、跨店库存调拨。
6. 测试集需求均值 4.42 低于训练集 4.93（全部行的 `demand_realized` 均值），源于 8 月季节性回落，是有意的分布漂移。

## 8. 第二、三、四次作业

**第二次作业**（`src2/`、`experiments2/`、`paper2/`）：在同一测试集比较分割估计、NW 核、KNN 与 LightGBM，发现 LightGBM 点估计最低但按日 bootstrap 差值区间跨 0；定价回放说明预测更准不等于利润更高，逐时段单期最优规则不如晚市折扣护栏。P0 级的库存状态不一致、无库存时段被过滤、测试集选模型等问题已修复并留痕于 `experiments2/changes.md`。

**第三次作业**（`src3/`、`experiments3/`、`paper3/`、`reports3/`）：围绕「寻找核方法的变形，以处理所提供数据」，在固定分块与同一高斯核下筛选五类变形，选定局部线性核；用同生成器换种子的确认数据 B、配置冻结后一次性评价，主判定 `not_supported`（4 折 MAE −5.04%，但整体与 5/6 折有代价、bootstrap 区间上界为正）。主判定冻结后的十种子固定带宽复核把 4 折效应界定在相对 $\pm3\%$ 并排除 8\% 门槛；补齐 8/8 SKU 覆盖、50 天测试期的版本 C 仍判 `not_supported`（4 折相对改善 3.30\%，内部与整体代价未过非劣）。同带宽与 A/B 双种子对照、变形试点、十种子复核、版本 C 协议、偏差记录、功效分析与经营规则见 `reports3/experiment_analysis.md` 第 13--15 节、`reports3/deviations.md` 及 `paper3/revision_notes.md`。

**第三次作业（调整后）**：按 `adjustment_prompt.docx` 在 `assignment3` 上新增策略价值评估实验。修复行为策略 `daily_shock` 泄露并按探索率 $\varepsilon\in\{0.15,0.30,0.50\}$ 重新生成日志（`data/ope_experiments/`），实现有限期 Kernel FQE（乘积核 KRR + Nyström）并与 Linear FQE、IPS、SNIPS 在同一 Bellman 目标下比较，以 200 个蒙特卡洛种子的模拟器独立回放为真值。结果：Kernel FQE 在 9/9 个设置上 RMSE 低于 Linear FQE（低 6%–54%）与 IPS/SNIPS，平均偏差为真值的 −3.4% 至 +0.8%，覆盖率平均 0.97；但并非无偏、排序不如 Linear FQE、验证选参不一致且 $h_s=6.0$ 位于网格上界。审计、协议、结果与变更见 `reports3/ope/`；旧 NW/LL 需求估计的 `not_supported` 判定与冻结结果保留不动。

**第四次作业**（`src4/`、`experiments4/`、`paper4/`）：围绕「把局部化方法从核邻域改造成可加平滑」，用 B 样条基、二阶差分惩罚与 Poisson 对数连接建立广义可加模型（GAM），在 120/30/30 天的时间切分上冻结选参、测试集只评价一次。原选参网格 λ 为 {0.1,1,10,100}，冻结 λ=100；验证集扩展网格显示 λ=300 的 MAE 最低（2.4262）、λ=1000 的 EDF 更低（24.4）且 4 折 MAE 更低（8.8491），λ=100 不是扩展网格的内部最优，但主模型仍保留 λ=100，不用测试集重选。测试集 2,705 行上 GAM 的 MAE 为 2.283、LightGBM 为 2.279，按营业日聚类的 bootstrap 差为 $+0.004$（95% 区间 $[-0.065,+0.068]$），不能宣称 GAM 总体更准；GAM 的 RMSE 3.332 与 $R^2$ 0.700 优于 LightGBM 的 3.562 与 0.657。4 折只有 33 行，GAM 的 MAE 8.259 低于 LightGBM 的 8.347，并把符号偏差从 $-4.97$ 收窄到 $+1.65$，但差值区间仍跨 0；边界（折扣 $\le0.5$）上 GAM 反而略差。全样本 Pearson $\varphi=1.506$、4 折 3.511，quasi-Poisson 校正后 4 折带约扩大 1.87 倍、其他变量约 1.23 倍；NB GLM 敏感性（2.517/2.386）未优于冻结 Poisson GAM（2.283），故只降级区间解释、不更换主模型。第 4.4 节把泛化能力与原生效应及可加结构放在一起比较（`src4/make_pareto_incremental.py`）：泛化一侧在含 RMSE、4 折 MAE 或 4 折绝对偏差的目标组上 GAM 与 LightGBM 互不支配，只看总体与边界 MAE 时 GAM 被 LightGBM 支配。原生结构清单 GAM 与 OLS 同为 4/4，NW、LL 与 LightGBM 为 0/4；这是自定清单而非通用量表，若按校准区间口径五个模型均为 0。策略回放已用 `src4/replay_v2.py` 修正为每策略独立维护历史并滚动更新 `demand_forecast`（23,520 条决策记录状态核验最大误差 0.0），采用 50 种子共同随机数配对：`tiered_rule` 平均仿真利润最高（70,866.2 元），护栏 GAM 第二（70,467.8 元）；护栏 GAM − 护栏 LightGBM = +1,797.5 元（95% CI [1,753.6, 1,841.4]，50/50 种子为正），但回放预测 MAE 为 GAM 1.921 对 LightGBM 1.707，同状态折扣选择分歧率 85.1%，利润差来自折扣动作及销量—报废—缺货路径而非预测更准。利润均为扣除固定制作成本 57,434.4 元后的仿真利润；50 种子只反映固定仿真器、模型和策略形式下的需求随机性，不代表结构不确定性、真实门店因果效果或动态最优。字段与复现守卫的已知限制见 `src4/README.md` 与 `experiments4/results/README.md`。

Double DQN、Gymnasium 环境与多期 MPC 仍是规划，仓库中没有对应实现。


第四次作业正式稿为 `paper4/main.pdf`（15 页）。增量修订与审计整合的新增分析见 `src4/revision_analysis.py`、`src4/make_pareto_incremental.py`、`src4/replay_v2.py` 及 `src4/audit_*.py`，不修改原冻结文件；`experiments4/results/audit/` 与 `experiments4/results/replay_v2/` 为独立输出，`reports4/stage_c_results.md` 记录审计口径与复现命令。
