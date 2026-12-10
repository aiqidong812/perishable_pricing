# 仓库审查与实现状态（更新至 assignment2 当前提交）

审查对象：`github.com/aiqidong812/perishable_pricing`，分支 `assignment2`。
本文档记录第二次作业完成后的实现状态，不再保留阶段 A 的“尚未实现”结论。

## 当前实现

| 模块 | 文件 | 状态 |
|---|---|---|
| 数据读取与切分 | `src2/data.py` | `load_all()` 20,160 行、`load_valid_decisions()` 16,491 行；编码只在训练集拟合 |
| 全局基线 | `src2/models.py::GlobalGBM` | LightGBM，叶子 31/63 由验证集选 |
| 分割估计 | `src2/models.py::Partition` | 三种分割键，空块层级回退 |
| 核估计 | `src2/models.py::KernelNW` | SKU×时段分块，块内折扣率、库存两维高斯核 |
| KNN | `src2/models.py::KNN`、`BlockKNN` | 35 维、26 维、分块两维三组消融 |
| 预测实验 | `src2/run_experiments.py` | 主比较、分组误差、敏感性、样本规模、标签稳健性、按日 bootstrap |
| 定价回放 | `src2/pricing.py` | 完整七时段，按当前库存重建特征，共同随机数，毛利下限 |
| 单时段示例 | `src2/example.py` | 与主表一致的 26 维 KNN 配置 |
| 一键复现 | `src2/run_all.py` | 实验 → 回放 → 示例 → 作图 |
| 测试 | `tests/test_pipeline.py` | 行数、指标、矩阵形状、分割回退、七时段覆盖、策略分母一致、利润恒等式 |

## 数据事实

- 仿真日志 20,160 行 × 38 列；有效决策行 16,491；训练/验证/测试 11,061 / 2,725 / 2,705。
- 价格覆盖：原价 52.4%、9 折 24.1%、4 折 1.1%（仅四个 SKU）。
- 第一次作业的真实数据与仿真器未改动。

## 仍存在的边界

仿真数据、单时间切分、单随机种子；回放特征在晚市可能超出训练库存分布；未做跨门店/跨 SKU 留出与受控价格覆盖实验。这些写在论文第 5 节。
