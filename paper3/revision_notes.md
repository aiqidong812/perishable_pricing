# Assignment 3 论文与实验优化说明

本轮按 `assignment3_优化任务书.md` 的审查意见修改。主判定仍为 `not_supported`，`frozen_config.json`、`decision.json`、`main_results.csv`、`test_predictions.csv` 与所有 bootstrap/稳定性结果均未改动；改动涉及论文表达与结构、两处口径修正、一个归因补充实验，以及文档和测试一致性。逐项前后差异见 `reports3/deviations.md` D10--D12；第二轮合并多种子与版本 C 见本文第 5 节及 D13--D15。

## 1. 呼应作业题目

- 标题与副标题改为聚焦「核方法的变形」与「所提供数据」，删去以项目推进为主线的副标题。
- 新增 1.2「既往需求与核方法性质的对应」：把可追溯性（ESS 7.10、最大权重 0.6083）、局部异质（8 SKU × 7 时段、47.65% 单价格点）、稀疏区间的偏差可诊断（33 行、1.21%）、变形可控四条需求逐条挂到数据事实上；1.3 三次作业回顾与 1.4 四层框架压缩，腾出篇幅（框架图当时缩小保留，第二轮改为文字表述）。
- 2.3 改名为「为什么用核方法处理这份数据」，从折扣档离散、35 维特征中 31 维 one-hot、SKU/时段异质、无法识别全局弹性四个数据事实正面回答，不再只论证「为了归因干净」。
- 新增 3.5「变形的候选与筛选」与表：把仓库里已有、原先只写在 `reports3/` 的五类变形（逐点 kNN 距离带宽、分块 LOO、局部二次、部分线性、保序核、局部线性）在正文并列，按「为检验 X 做了 A，结果 B，故选 C」组织。
- 第 5 节改为「结论」，以三条判断和一条定价主张开头，原四小节回顾/限制/路线压缩为 5.1 一小节。

## 2. 口径修正与补充实验

- `src3/run_experiments.py` 的置换检验由 `kernel_cols[1]=33`（期初库存）改回 `kernel_cols[0]=32`（标准化折扣率），与文件名和论文表述一致。重跑 200 次重排后零分布均值由 −0.3426 变为 −0.0611、95% 分位由 0.2638 变为 0.2887，p 仍为 0.004975（1/201 分辨率下限），主判定不变；JSON 增加 `permuted_col`、`permuted_feature`、`p_resolution` 三个记录字段。
- 表 6 脚注由「按相对增幅 0.02 计」改为与 `decision.json`、`deviations.md` D1 一致的「按绝对差 ≤0.02 件/时段计」。
- bootstrap 的非负比例不再称为单侧 $p$ 值；`src3/evaluate.py` 增加 `p_one_sided_definition` 记录字段，表 5 列名改为「非负比例」。
- 新增 `experiments3/scripts/14_same_bandwidth_ab.py` 与 `same_bandwidth_ab.csv`：用正式代码在 A（提供数据）与 B（确认数据）上做同带宽 NW/LL 对照。4.7 据此重写，不再写「同带宽对照应作为后续工作」，并给出 A/B 双种子的整体口径反转与 4 折方向一致；这些是探索性归因补充，不替代冻结结果。
- 4.9 补功效分析：按 `bootstrap_a04_replicates.csv` 的差值分布，区间上界降到 0 以下需 ≥5.72% 的观测改善，8% 门槛更严；6/8 的 SKU 阈值在只有 4 个可评价 SKU 时结构性不可评价。
- 4.7 补「选参待遇不对等」（NW 沿用 A 基线、LL 在 B 验证集选参）与 ridge 的 $\lambda$ 随 $h$ 耦合；4.6 补负对照 `floor`/`clip` 的带宽上界差异与置换分辨率；`sku_loo.csv` 明确为不重训模型的剔除式检查。

## 3. 经营落点与表达

- 4.8 由五条「不能写成什么」改为带触发条件的规则表：深折护栏（ESS < 7.10 或最大权重接近 0.6083 时不自动执行）、退档/人工复核、按折扣档分区用模型、界面与考核口径、上线前最小验证；每条挂数字依据与适用边界，并声明阈值来自仿真分布、未做回放、不承诺收益。
- 摘要数字串由 32 个降到约 15 个，末句给经营落点；「带宽不同不能归因」「不能把 MAE 写成利润」等重复限定合并到一处；编号排比与四组连排（4.8/4.9/5.2/5.3）压缩；删去「另一成员执行、尚未返回」等按人叙述。

## 4. 工程一致性

- `src3/run_experiments.py` 新增 `--stage drift`，用与 `select_bandwidth.py` 相同的摘要算法打印冻结与当前代码哈希；`code_files_sha256` 明确为记录字段而非运行时门禁（D4/D9 已记录漂移，阻断会让已发布流程不可运行）。
- `experiments3/README.md`、`reports3/deviations.md`、`reports3/experiment_analysis.md` 同步补充脚本、结果、命令与三节分析；`tests/test_kernel.py` 补三条断言。
- `main.pdf` 经本机 TeX Live 2025 XeLaTeX 两次编译：单栏、A4、15 页，无未定义引用，仅两处 Underfull \hbox 排版提示。


## 5. 第二轮：合并 `assignment3_multiseed` 的多种子与版本 C 成果

本轮把队友在分叉分支上完成的两组实验合入 `assignment3`。基底仍是第一轮重构后的论文，`frozen_config.json`、`decision.json`、`main_results.csv`、`test_predictions.csv` 与 B 的 bootstrap/稳定性结果逐字节未变；`not_supported` 主判定不变。

- 实验资产：`experiments3/results/multiseed/`（10 种子、固定带宽重跑与池化）、`results/version_c/`（版本 C 冻结与一次性评价）、`scripts/20--23`、`src3/simulate_multiseed.py`、`src3/simulate_c.py`、6 份协议/差异报告、`paper3/figures/fig3_multiseed.png` 与两处数据目录，全部合入。
- 代码合并：`src3/data.py`、`select_bandwidth.py`、`run_experiments.py` 采用含 `--version {B,C}` 的版本以支持 C 复现，同时补回第一轮的 `--stage drift`、`report_code_drift`、置换列按特征名断言与 `p_resolution` 字段；`src3/evaluate.py` 补回 `p_one_sided_definition`。`tests/test_kernel.py` 的置换列断言改为按特征名与一致性校验。
- 论文新增 4.8「十种子复核：把样本不足与效应大小分开」与 4.9「版本 C：补齐 SKU 覆盖后的预注册复制」，正文给出池化表、C 主结果表与多种子图各一，逐种子 10 行表由图 4(b) 承载以避免信息重复。摘要、定价规则、讨论与局限、结论、后续路线同步接到新证据：8% 门槛被排除、效应停在 ±3%、内部档代价在独立样本与 C 上重复出现，护栏不因换种子或扩同类样本而放宽。
- 篇幅：新增约 3 页内容靠去重与排版压缩腾出——删与 1.4 节文字重复的四层框架 TikZ 图、逐种子表改由图承载、四张图统一收窄、行距与段距回调、参考文献字号收紧、末页用 `\enlargethispage` 收束。XeLaTeX 两次编译仍为单栏 A4 **15 页**，无未定义引用、无 Overfull。
- 文档：`experiment_analysis.md` 新增 13--15 节；`deviations.md` 追加 D13--D15 并把两套 D10--D12 的编号冲突消解；`experiments3/README.md`、`paper3/README.md`、本报告与根目录 README 同步。

## 6. 第三轮：按调整要求扩展为 Kernel Fitted Q Evaluation

本轮按 `adjustment_prompt.docx` 在 `assignment3` 最新提交 `86f1deb` 上新增策略价值评估实验并重写论文，**五节结构与标题角色保持不变**（应用场景与问题需求；指标讨论与核方法选择；目标算法；实验结果与讨论；结论）。上一轮的 NW/LL 结论与冻结文件未改动，作为「前期工作与继承的事实」写入第 1.2 节；旧的 `fig3_*` 图与 `make_figures.py` 保留未删。

- 数据：修复行为策略中不可观测 `daily_shock` 泄露（新规则与旧规则在 4.10% 的有效行上动作不同，探索标记与 `daily_shock` 相关系数 0.0057）；按 $\varepsilon\in\{0.15,0.30,0.50\}$ 各 10 种子生成 30 份日志（`data/ope_experiments/`，63 个文件），SeedSequence 三流 CRN，行为概率精确写入；七项机械审计、CRN 检查与无泄露特征检验全部通过，Go/No-Go 报告见 `reports3/ope/feasibility_audit.md`。
- 方法：有限期向后 FQE（$\gamma=1$，终期报废计入第 7 时段奖励，死状态解析价值），乘积核 $K_S\cdot K_A$ 的 RKHS + KRR，Nyström（200 地标点）与精确 KRR 单元测试一致；Linear FQE（71 维设计、相对岭）共享同一状态/动作/奖励/终止/Bellman 目标；IPS/SNIPS 不截断；200 MC 种子独立回放给出模拟器真值。协议冻结于 `reports3/ope/protocol.md`。
- 结果：9 个设置上 Kernel FQE 的 RMSE 全部低于 Linear FQE（低 6%–54%）、全部低于 IPS/SNIPS（SNIPS 为 2.5–10.6 倍）；平均偏差为真值的 −3.4% 至 +0.8%，覆盖率平均 0.97；但 Kernel FQE 并非无偏、排序不如 Linear FQE、验证 MSE 只 4/9 偏向核、$h_s=6.0$ 位于网格上界、运行时间约为线性/IS 的几十倍。完整表格见 `reports3/ope/results_analysis.md`。
- 论文：`main.tex` 重写（含 6 张图、7 张表、21 条真实文献），`main.pdf` XeLaTeX 两次编译，单栏 A4 **15 页**，无未定义引用、无 Overfull；摘要、讨论与结论均明示真值为模拟器真值、非现实利润，不声称隐私优势。`reports3/ope/change_log.md` 记录新增/修改文件清单与复现命令。

## 7. 第四轮：按论文反馈润色（不改任何实验数字）

本轮只改 `main.tex` 的文字与版式，所有数据、表格与结论未动：

- 标题下新增组员名单：董艾祺、李书婷、袁颢珂、杨梓彤（`pdfauthor` 同步）。
- 摘要的设问句改为陈述句，删除问号；研究问题列表（RQ1--RQ3）保留问号。
- 口径修正：全文不再出现「前三次作业」——摘要与 1.1 节改为「前两次作业」，1.2 节叙述改为「前两次作业 + 本作业的前期工作」，2.4 节改为「本作业前一轮的 NW/LL 核回归」。
- 删除正文中对 markdown 文件的引用（`feasibility_audit.md`、`protocol.md` 路径与「可行性审计报告」提法），改为正文内交叉引用（1.2 节引 3.5 节）与行内结论；1.4 节不再指向 `reports3/ope/` 目录。
- 术语与行文：`DGP`→「仿真机制/数据生成机制」，删「Phase 1--3」内部代号；「深折数据增多」「两项因素必须同时进入结论」等短句改写为完整表述。
- 数据回到业务场景：ESS 1.49--11.48/480 与 5--17 条独立轨迹、单条 SKU-day 利润 153/148/144 元、策略差距占月利润 2.2%--3.7%、Kernel RMSE 约月利润 3%（每 SKU-day 约 5 元）、IPS 低估一半以上、深折扣占比每百条约 1→3.5 条、每店每天报废约 30→15 件、Q 值量级对应全天利润等。
- 修正表 3 标题中不存在列（「最小行为概率」）的提法。
- XeLaTeX 两次编译：单栏 A4 **15 页**，无 Overfull、无未定义引用。
