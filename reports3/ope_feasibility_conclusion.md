# OPE 可行性结论（短版）

**结论：仿真器审计和策略回放通过；基于 B 日志的 OPE 不通过。**

1. **仿真器可用，但真值有边界。** 账目、库存守恒、到期规则和行为概率均通过重算；仅 1 行因 `daily_shock` 保留 4 位小数导致 `nearest` 翻转。`demand_mean_latent`、`daily_shock` 不可作为可部署状态；`demand_forecast` 是截断销量的扩展均值，不是未截断需求。
2. **B 条件回放给出了稳定的策略价值。** 200 个种子下，behavior 为 68,757 元（95% CI 68,609–68,905），覆盖 B 的 68,710 元；dynamic 为 71,560 元，相对 behavior 的配对差 +2,802 元（95% CI +2,742 to +2,862）。这是指定 DGP 下的候选策略价值，不是门店利润。
3. **OPE 没有可用的动作支持。** 480 个 SKU-day 中，fixed 0.9、time rule、dynamic 的 ESS 仅为 1.49、4.55、11.48；75.7%、61.9%、45.5% 的日志动作目标概率低于 0.05。IPS 把 fixed 0.9 估成 4,147 元（真值 68,258），dynamic 估成 32,638 元（真值 71,560）。
4. **核化没有修复问题。** Kernel-DM 的 RMSE 为 2,669–4,256，DM 为 2,850–4,281；Kernel-DM 只在 3/4 个策略上更低，且真实排序 `dynamic > time > behavior > fixed` 没有被任何估计器恢复。问题在 overlap，不在核函数。
5. **决策：** 不把核化 OPE 写成论文结论，不声称动态策略在真实门店提升利润；下一步应补目标动作附近的探索/日志、按日期簇评估、单独建模库存转移。C 未入库，不能声称独立复核；改变探索率的受控稀疏实验也未运行，因此结论只针对冻结的 B 日志。

完整审计见 `reports3/simulator_ope_feasibility_audit.md`，结果见 `experiments3/results/ope_validation/`。
