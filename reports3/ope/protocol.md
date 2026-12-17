# OPE 实验协议（Kernel FQE 与基线）

本文件冻结实验设计、估计器定义、调参协议、真值协议与指标口径，对应调整要求 Stage 3–6。所有实现位于 `src3/ope/`，脚本位于 `scripts/ope_*.py`，结果位于 `data/ope_experiments/` 与 `experiments3/results/ope/`。

## 1. 研究问题

在稀疏价格动作（折扣档离散、深折档出现少）的条件下，核方法的 Fitted Q Evaluation（Kernel FQE）能否改善动态定价策略价值的离策略评估？比较对象为同设定下的 Linear FQE、IPS 与 SNIPS；评估对象为三个固定目标策略 `fixed_09`、`time_rule`、`dynamic`。

## 2. 数据生成（探索率受控）

- 生成器：`src3/ope/simulator.py`，DGP 参数与 `scripts/05_simulate.py` 相同（8 SKU、2 门店、7 个 2 小时时段、180 天、2024-03-01 起、120/30/30 天切分、NB 需求 k=12、类别弹性、促销 lift 0.12、毛利下限 0.15、日冲击 σ=0.10、生产噪声 σ=0.18、安全库存 0.12–0.38、天气 Markov 链）。
- 行为策略：`π_b(a|s) = (1−ε)·1[a=a*(s)] + ε/|A(s)|`，`a*(s)` 为可观测启发式（`expected_rest` 只用门店/星期/季节/天气与时段份额尾部，不含 `daily_shock`），`A(s)` 为满足毛利下限的可行折扣集合；`action_prob` 精确写入。
- 探索率：ε ∈ {0.15, 0.30, 0.50}；每个 ε 10 个种子（20250601–20250610），共 30 份日志。测试期目标策略不变（ε_soft=0.10），定义跨 ε 完全一致。
- 随机数：`SeedSequence(seed).spawn(3)` 分为环境流、需求流、行为流；需求分位数与探索均匀数整块预生成，同一 seed 下跨 ε 共享（CRN），改变 ε 不改变其他随机条件。
- 日志检查：库存恒等式、slot 衔接、利润恒等式、可行掩码、动作概率重算（最大误差 0）、CRN 一致性；详见 `reports3/ope/feasibility_audit.md` 与 `data/ope_experiments/ope_data_manifest.csv`。

## 3. Episode、状态、动作与奖励

- 以 SKU-day 为一条 episode，固定 7 步（t=1..7，对应 slot）；每日库存重置，`γ=1`。
- 状态特征 13 维（`src3/ope/features.py`，`STATE_FEATURES`）：`log_available`、`shelf_life_remaining_h`、`urgency`、`log_forecast`、`log_forecast_rest`、`log_inv_pressure`、`log_sku_cum_ratio`、`log_store_cum_ratio`、`obs_mult`、`base_daily_demand`、`list_price`、`unit_cost`、`temperature_c`；SKU 以类别变量进入核/设计矩阵。前向信息只使用严格早于当前 slot 的销售与预测（`features.py` 的向量化计算）。标准化参数只在拟合集（train 或 train+val）的有效行上估计。
- 动作：7 档折扣 `[1.0,0.9,0.8,0.7,0.6,0.5,0.4]`，但每个 SKU 仅可在可行档位上取动作（毛利约束）。无库存行 `action_valid=0`，不计入拟合，价值取解析死状态值（0 或当期已计报废后的 0）。
- 奖励：该类行的 `profit = revenue − cogs − waste_cost`；终期（slot 7）残余库存计清货报废成本，已包含在 slot-7 奖励中，因此轨迹回报之和等于 SKU-day 总利润。

## 4. 估计器

### 4.1 有限期 Kernel FQE

对每个目标策略 π 与每个 slot t=1..7 从后向前拟合 `Q_t(s,a)`：

1. t=7：目标 `y = r_7`（含终期报废），在有效行上拟合 KRR；
2. t<7：目标 `y = r_t + Q_{t+1}(s_{t+1}, ·)` 对 π 的期望 `Σ_{a'} π(a'|s_{t+1}) Q_{t+1}(s_{t+1},a')`（无库存下一状态取 0）；用上一个 slot 模型预测所有动作概率加权；
3. 策略价值估计 `V̂(π) = Σ_episodes Σ_t E_{a∼π(·|s_t)} Q_t(s_t,a)`（估计目标为 30 天测试日志上的 480 条 episode 总期望利润）。

核与近似（`src3/ope/kernel_fqe.py`）：
- 状态核：高斯 RBF `K_S(s,s') = exp(−½ Σ_j ((s_j−s_j')/h_s)²)`；SKU 类别模式 `cat_mode` 取 `indicator`（不同 SKU 核为 0）或 `numeric`（SKU 作为标准化数值维进入距离）；
- 动作核：`gaussian` 时 `exp(−½((d_a−d_a')/h_a)²)`，`indicator` 时 `1[a=a']`；
- 乘积核 `K = K_S · K_A`；KRR `α = (K+λI)^{-1} y`；
- Nyström 近似：地标数 m=200（`indicator` 类别模式按 SKU 分层抽取，其余均匀抽取；地标随机种子随 slot 固定，`base_seed=20250601 + 1009·slot`）；`K_mm = L L^T`（Cholesky，jitter 1e-8），`Φ = K_nm L^{-T}`，`w = (Φ^TΦ + λI)^{-1} Φ^T y`，`β = L^{-T} w`，预测 `Q̂(x) = k_m(x)^T β`（`k_m(x) = K_{·,x}^T L^{-T}`），实现见 `kernel_fqe.py: NystromKRR`。
- 精确 KRR（`ExactKRR`）用于正确性验证：m=n 时 Nyström 与精确解逐元素一致（单元测试 `test_nystrom_matches_exact_when_m_equals_n`），并与闭式解一致。

### 4.2 Linear FQE

同一状态、动作、奖励、终止与 Bellman 目标。设计矩阵 φ(s,a) = [1, s(13), SKU one-hot(8), 动作 one-hot(7), 动作⊗6 个交互特征（`log_available`、`urgency`、`log_forecast_rest`、`log_inv_pressure`、`log_sku_cum_ratio`、`obs_mult`）× 7 = 42]，共 71 维；岭回归 `(Φ^TΦ+λ diag(0,1,...))w = Φ^T y`，`λ = λ_rel · n_valid`，截距不惩罚（`src3/ope/linear_fqe.py`）。

### 4.3 IPS 与 SNIPS

以 SKU-day 为轨迹单位：`w = Π_{t: valid} π(a_t|s_t) / b(a_t|s_t)`，`G = Σ_t r_t`（SKU-day 总利润）。

- `IPS = Σ_i w_i G_i`（30 天测试期 480 条 episode 总价值）；
- `SNIPS = N · Σ_i w_i G_i / Σ_i w_i`，`N = 480`（使 SNIPS 与 IPS 同为 30 天总额量纲）；
- 分母 `b(a_t|s_t)` 为日志精确 `action_prob`；权重不做人为裁剪（按调整要求如裁剪须记录，本文不裁剪以保持定义透明），改为报告 ESS、最大权重、`w>10`、`w>100` 占比与 bootstrap 离散度。

### 4.4 不确定性

对测试期 30 个营业日做按日簇 bootstrap（500 次，种子 7717）：重置采样日期、合并当日全部 episode，重算统计量；给出 95% 百分位区间。FQE 的 bootstrap 只对测试期 episode 价值重采样（模型固定，不再拟合），口径为「固定模型下策略价值的抽样不确定性」；IPS/SNIPS 的 bootstrap 同时重采样权重与回报。

## 5. 调参协议

- 调参只用调参日志 `eps × seed 20250601` 的前 150 天：train（120 天）拟合，val（30 天）选择；测试 30 天完全不参与。
- 选择准则：验证期一步 Bellman 目标均方误差（`validation_bellman_mse`：用 train 拟合的模型，在 val 每个有效行计算 `r_t + γV̂_{t+1}(s_{t+1}) − Q̂_t(s_t,a_t)` 的平方均值，再对全部 slot 与有效行合并；需要说明此准则对 7 个 slot 是联合的标量）。每个 (estimator, ε, target policy) 选一个配置，跨 10 个评估种子冻结。
- Kernel 网格（36 个配置）：`cat_mode ∈ {numeric, indicator}` × `action_kernel ∈ {gaussian(h_a∈{0.1,0.2}), indicator}` × `h_s ∈ {2,4,6}` × `λ ∈ {0.3,1.0}`，`n_landmarks=200`。
- Linear 网格：`λ_rel ∈ {1e-4,1e-3,1e-2,1e-1}`。
- 选定后，每个评估日志用 train+val（150 天）重新拟合（标准化参数同步重估），在 test（30 天）上评价一次；同一配置跨 seed 不变。
- 完整搜索记录：`experiments3/results/ope/validation_grid.csv`、`selected_hyperparams.csv`。

## 6. 模拟器真值协议

- 独立回放：`src3/ope/simulator._episode_static` 用 `SeedSequence([mc_seed, 7706]).spawn(3)` 生成环境/需求/动作流，与日志种子无关；评估窗口为最后 30 天，480 条 episode（30 天 × 2 门店 × 8 SKU），与日志测试期同分布但不同随机抽样。
- 每次 MC 重复内，三个策略共享同一环境、需求分位数与动作均匀数（CRN），因此策略间差异为配对差。
- 200 个 MC 种子（90001–90200）；目标策略同为 ε_soft=0.10 的 `fixed_09`、`time_rule`、`dynamic`（`src3/ope/policies.py`）。
- 真值 = 480 条 episode 的 30 天利润总和的 MC 均值，报告标准误与 t 分布 95% 区间；另报告收入、COGS、报废成本、报废率、售罄率、毛利率。称之为**模拟器真值**，不是真实门店利润。

## 7. 指标

- 对每个 (ε, target policy, estimator) 跨 10 个日志种子：Bias = mean(estimate) − truth，MAE、RMSE、Variance（样本方差，ddof=1）、sd；相对偏差；95% CI 覆盖率；平均 CI 宽度；平均运行时间（拟合 + 测试评价，不含数据加载与特征计算，单位秒）；IPS/SNIPS 的 ESS（`(Σw)²/Σw²`，满分 480）、ESS 占比、最大权重中位数。
- 策略排序：每个 (ε, seed, estimator) 对三个策略的估计值排序，比较真实排序 `dynamic > time_rule > fixed_09`；报告 top-1 命中率、完全一致率、Spearman 相关，以及跨全部种子的总体值。
- 动作支持：行为日志各折扣档占比、动作格覆盖率、测试期目标策略概率最小值/中位数、`π_t(a|s)<0.05` 占比、目标规则动作在 train+val 出现率、IPS 权重分布（中位数、95 分位、`w>10`、`w>100` 占比）。

## 8. 可解释性、隐私与依赖

- 可解释性（`scripts/ope_analyze_results.py::interpretability`）：对选定 Kernel FQE（ε=0.30、dynamic、调参日志 train+val 拟合），输出代表性状态（SOU、中位状态）在低/高压状态下的 `Q̂(s,a)` 对折扣曲线（slot 1/3/5/7）、按库存压力四分位的贪心折扣分布、以及各状态特征 10→90 分位变化对 `max_a Q̂` 与 Q 极差的影响（部分依赖式敏感性）。
- 数据为仿真经营数据，不含顾客个人信息；不据此声称任何隐私优势。
- 依赖仅 numpy、pandas、scipy、matplotlib（与原有仓库一致）+ Python 标准库 `unittest`。

## 9. 复现

```bash
py -m unittest tests.test_ope
py scripts/ope_generate_data.py
py scripts/ope_run_experiments.py
py scripts/ope_analyze_results.py
```

全流程（30 份日志 7.4 s/份约 4 分钟；全实验约 25–30 分钟）。`scripts/ope_run_experiments.py` 支持 `--eps`、`--seeds`、`--truth-seeds`、`--n-boot`、`--reuse-validation` 用于冒烟测试。
