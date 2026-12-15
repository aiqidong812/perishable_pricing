# C 数据生成器与冻结复制脚本的差异

`src3/simulate_c.py` 由 `src3/simulate_replication.py`（数据 B 生成器，commit e9b8b9e）复制后修改，按 `reports3/dataset_c_design.md` 的推荐方案 P2 只改三类内容：

1. 文件头 docstring 增补 C 版本说明；
2. 常量：`RNG_SEED` 改为新种子 20260701；`split` 由 120/30/30 天改为 100/30/50 天；`SKUS` 表 SAN 的 `cost_ratio` 0.42 → 0.36；`MARGIN_MIN` 0.15 → 0.05；
3. 输出路径改到 `data/processed/version_c/` 与 `experiments3/results/version_c/`，加 A/B 覆盖守卫，并自动创建输出目录；`params` 字典加 `version` 与 `design_changes` 两项元信息。

需求模型、行为策略权重、`EPSILON=0.15`、折扣网格、日历与温度/季节锚点、切分规则以外的随机数调用顺序均未改动。因此本生成器不复现 A/B 的任何行，也不是 B 的替代版本，而是独立的数据版本 C。试跑（设计中，种子 20260301–20260303）与正式 C（seed 20260701）使用同一份代码，仅种子与路径不同；正式 C 的种子是在试跑之后另选的、试跑中未出现过的种子。

生成命令（仓库根目录）：

```
python src3/simulate_c.py
```

差异全文（`git diff --no-index -U3 src3/simulate_replication.py src3/simulate_c.py`）：

```diff
diff --git a/src3/simulate_replication.py b/src3/simulate_c.py
index dd6bba2..37ee0e9 100644
--- a/src3/simulate_replication.py
+++ b/src3/simulate_c.py
@@ -1,4 +1,18 @@
 """
+Data version C of the synthetic bakery markdown-pricing log (assignment 3).
+
+Copy of `src3/simulate_replication.py` (frozen data B, seed 20250601) with the
+P2 design changes recorded in `reports3/dataset_c_design.md`:
+
+1. split 120/30/30 -> 100/30/50 days (test window 50 days, same 180-day calendar);
+2. SKU SAN cost_ratio 0.42 -> 0.36 (so a=0.4 is feasible at a 5% margin floor);
+3. MARGIN_MIN 0.15 -> 0.05 (so CAK/SOU/TOA also reach a=0.4: 8/8 SKUs feasible).
+
+RNG seed, output paths and directory creation are C-specific; the demand model,
+behaviour-policy weights, epsilon (0.15), discount grid, calendar and random
+draw order are otherwise unchanged. The exact diff is recorded in
+`reports3/dataset_c_sim_diff.md`. This file never writes to the A/B data paths.
+
 Generate a calibrated synthetic markdown-pricing log for fresh bakery products.
 
 Design
@@ -18,13 +32,25 @@ Output: one row per store x SKU x day x slot (2 x 8 x 180 x 7 = 20,160).
 from __future__ import annotations
 
 import json
+from pathlib import Path
+
 import numpy as np
 import pandas as pd
 
-RNG_SEED = 20250601
-OUT_CSV = "data/processed/bakery_pricing_log_seed20250601.csv"
-OUT_PARAMS = "experiments3/results/sim_params_seed20250601.json"
-OUT_SUMMARY = "experiments3/results/sim_summary_seed20250601.json"
+RNG_SEED = 20260701
+OUT_CSV = "data/processed/version_c/bakery_pricing_log_C_seed20260701.csv"
+OUT_PARAMS = "experiments3/results/version_c/sim_params_seed20260701.json"
+OUT_SUMMARY = "experiments3/results/version_c/sim_summary_seed20260701.json"
+
+# guard: this generator must never write to the frozen data A or B paths
+_FROZEN = {
+    Path("data/processed/bakery_pricing_log.csv").resolve(),
+    Path("data/processed/bakery_pricing_log_seed20250601.csv").resolve(),
+}
+if Path(OUT_CSV).resolve() in _FROZEN:
+    raise SystemExit("refusing to overwrite frozen data A or B")
+for _p in (OUT_CSV, OUT_PARAMS, OUT_SUMMARY):
+    Path(_p).parent.mkdir(parents=True, exist_ok=True)
 
 rng = np.random.default_rng(RNG_SEED)
 
@@ -35,7 +61,7 @@ START = pd.Timestamp("2024-03-01")
 N_DAYS = 180
 dates = pd.date_range(START, periods=N_DAYS, freq="D")
 day_index = np.arange(1, N_DAYS + 1)
-split = np.where(day_index <= 120, "train", np.where(day_index <= 150, "val", "test"))
+split = np.where(day_index <= 100, "train", np.where(day_index <= 130, "val", "test"))
 
 # month-anchored seasonal factor (spring/summer bakery demand)
 anchor_month = np.array([3, 4, 5, 6, 7, 8], dtype=float)
@@ -78,7 +104,7 @@ SKUS = [
     ("SOU",  "欧包",       "面包",  22.0, 0.36, 48, 18),
     ("DAN",  "丹麦",       "酥点",   9.0, 0.33, 24, 30),
     ("BGL",  "贝果",       "面包",   6.0, 0.30, 24, 34),
-    ("SAN",  "三明治",     "三明治", 12.0, 0.42,  8, 38),
+    ("SAN",  "三明治",     "三明治", 12.0, 0.36,  8, 38),
     ("CAK",  "蛋糕切块",   "蛋糕",  18.0, 0.35, 36, 22),
 ]
 ELAST = {"面包": 1.60, "酥点": 1.90, "三明治": 2.20, "蛋糕": 1.50}
@@ -95,11 +121,17 @@ EPSILON = 0.15
 NB_DISPERSION = 12.0          # negative-binomial shape -> CV ~ 0.33 at mu=30
 DAILY_SHOCK_SIGMA = 0.10
 PROD_NOISE_SIGMA = 0.18
-MARGIN_MIN = 0.15          # gross-margin floor used for action masking
+MARGIN_MIN = 0.05          # gross-margin floor used for action masking (C: 0.15 -> 0.05)
 
 stores = [("S1", 1.00), ("S2", 0.87)]
 
 params = {
+    "version": "C",
+    "design_changes": [
+        "split 120/30/30 -> 100/30/50 days",
+        "SAN cost_ratio 0.42 -> 0.36",
+        "MARGIN_MIN 0.15 -> 0.05",
+    ],
     "seed": RNG_SEED,
     "n_days": N_DAYS,
     "date_start": str(START.date()),
```
