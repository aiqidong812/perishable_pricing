# 特征与标签审查（feature audit）

数据：`data/processed/bakery_pricing_log.csv`，20,160 行 × 38 列。
决策时点：每个“门店-SKU-时段”开始时，店长选择折扣档；预测任务在该时点给出售价对应的需求量。

## 1. 标签选择

| 候选 | 定义 | 优点 | 风险 | 结论 |
|---|---|---|---|---|
| `demand_realized` | 库存约束前的负二项抽样需求 | 不受缺货截断，直接对应需求函数 | 仅仿真可得，真实门店观测不到 | **主标签**（仅 `action_valid=1`） |
| `units_sold` | `min(需求, 可售)` | 真实门店唯一可得 | 缺货与售罄行被截断，系统性低估 | **稳健性标签**，用于报告“识别难度” |
| `demand_mean_latent` | 生成器的条件均值 | 无抽样噪声 | 含生成机制信息，部署不可得 | 仅诊断，禁止作标签或特征 |

`action_valid=0` 的 3,669 行是“无可售库存”的占位行，`demand_realized` 被写 0，**不得进入训练或评估**。

## 2. 字段逐项审查

| 字段 | 含义 | 决策时点可观测 | 泄漏风险 | 用途 |
|---|---|---|---|---|
| `date` / `split` | 日期 / 划分 | 是 | 低 | 切分，不入模型 |
| `store_id` | 门店 | 是 | 低 | 类别特征 |
| `sku_id` / `category` | 商品 / 品类 | 是 | 低 | 类别特征 |
| `shelf_life_hours` | 总保质期 | 是 | 低 | 数值特征（与 SKU 共线） |
| `slot_id` | 时段 1–7 | 是 | 低 | 类别/数值特征 |
| `weekday` / `is_weekend` | 星期 / 周末 | 是 | 低 | 类别特征 |
| `weather` | 天气 | 是（预报） | 低 | 类别特征 |
| `temperature_c` | 气温 | 是（预报） | 低 | 展示变量，不参与生成，可作对照 |
| `list_price` | 原价 | 是 | 低 | 数值特征 |
| `unit_cost` | 成本 | 是 | 低 | 用于毛利约束，不作预测特征 |
| `discount_rate` | 折扣档（动作） | 决策时选定 | 无 | **核心特征** |
| `price` | 成交价 | 由动作决定 | 无 | **核心特征**（与折扣共线，二选一） |
| `inventory_start` | 时段初库存 | 是 | 低 | 特征；注意它影响可售量而非需求 |
| `shelf_life_remaining_h` | 剩余保质期 | 是 | 低 | 特征；单批次下与 SKU×时段共线 |
| `demand_forecast` | 需求预测 | 是（前日扩展均值） | 中：由截断销量构造 | 特征，需在消融中单列 |
| `action_prob` / `heuristic_action` | 行为策略概率/档位 | 决策后可算 | 高 | 仅离线评估，禁止入预测特征 |
| `demand_mean_latent` | 条件均值 | 否 | **极高** | 仅诊断 |
| `daily_shock` | 当日共同冲击 | 否 | **极高** | 仅评估 |
| `demand_realized` | 潜在需求 | 否（事后） | 标签 | 主标签 |
| `units_sold` | 实际销量 | 否（事后） | 标签替代 | 稳健性标签 |
| `lost_sales` | 缺货损失 | 否 | 高 | 仅评估 |
| `expired_units` / `waste_units` | 过期/报废 | 否 | 高 | 仅评估 |
| `ending_inventory` | 时段末库存 | 否 | 高 | 仅评估 |
| `revenue` / `cogs` / `waste_cost` / `profit` | 财务结果 | 否 | 高 | 仅评估 |
| `stockout_flag` / `censored_flag` | 售罄/截断 | 否 | 高 | 仅评估 |

## 3. 允许进入模型的特征集

**主特征集（M1，与 `src2/data.py` 的 `CAT`/`NUM` 一致）**：`store_id, sku_id, category, slot_id,
weekday, weather, list_price, discount_rate, inventory_start, shelf_life_remaining_h`。

`demand_forecast` 当前未进入任何模型；它由截断销量构造，作为未来消融候选保留，不作为主特征。

**禁止**：`demand_mean_latent, daily_shock, demand_realized, units_sold, lost_sales, waste_units,
ending_inventory, revenue, cogs, waste_cost, profit, stockout_flag, censored_flag, action_prob,
heuristic_action`

## 4. 预处理规则

1. 类别变量 one-hot，类别集合只在训练集确定；验证/测试出现新类别时归入“其他”。
2. 数值变量标准化，均值与方差只在训练集拟合，再应用到验证/测试。
3. 缺失值：本数据无缺失；若扩展数据出现，用训练集中位数填充并记录。
4. 邻居库、分割边界、核带宽都只在训练集（调参时加验证集）上确定，测试集不参与。
5. 标准化后的距离才可用于 KNN/核；类别变量用 one-hot 的 0/1 距离，需在报告中说明权重。

## 5. 需要固定的口径

- 预测单位：件/时段。
- 评估样本：`action_valid=1` 的 16,491 行；训练/验证/测试按时间切分。
- WAPE 分母：测试集 `demand_realized` 之和；若某分组和为 0，报告 `n/a`，不除以零。
- 随机性：KNN 无随机性；LightGBM 固定 `random_state=42`；多种子实验仅用于稳定性检查。

## 6. 已知偏差

- 训练集需求均值高于测试集（季节回落），时间外推会放大误差，这是有意的分布漂移。
- 深折（0.4/0.5）样本少，局部方法在该区间的误差置信度低。
- `demand_forecast` 由截断销量构造，在缺货行偏低，作为特征会引入测量误差；M2 结果只能作为
  “加入预测特征是否有增益”的对照，不能当作无偏需求信号。
