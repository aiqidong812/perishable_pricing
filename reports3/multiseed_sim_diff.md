# 多子复制模拟器与冻结复制脚本的差异

`src3/simulate_multiseed.py` 由 `src3/simulate_replication.py` 逐字复制生成，只改了两处：

1. 文件头 docstring 增加多子说明（原有 docstring 内容保留在同一 docstring 内）；
2. `RNG_SEED` / `OUT_CSV` / `OUT_PARAMS` / `OUT_SUMMARY` 四行改为从 `argv[1]` 取种子并写入 `data/processed/multiseed/` 与 `experiments3/results/multiseed/`，并加一条“不得覆盖冻结数据 B”的守卫。

数据生成过程、行为策略（含 epsilon=0.15 探索）、日历、切分规则、随机数调用顺序均未改动。因此同一 seed 生成的 CSV 与冻结数据逐字节相同（见 `multiseed_protocol.md` 的校验记录）。

生成命令：

```
git diff --no-index src3/simulate_replication.py src3/simulate_multiseed.py
```

## 差异全文

```diff
diff --git a/src3/simulate_replication.py b/src3/simulate_multiseed.py
index dd6bba2..537e79f 100644
--- a/src3/simulate_replication.py
+++ b/src3/simulate_multiseed.py
@@ -1,4 +1,16 @@
 """
+Multi-seed variant of `src3/simulate_replication.py` (assignment 3).
+
+Identical data-generating process, behaviour policy, calendar and split rule;
+the only differences are the RNG seed and the output paths, both taken from
+argv[1], so each seed is an independent replication of the frozen protocol.
+Run from the repository root:
+
+    python src3/simulate_multiseed.py <seed>
+
+Diff against `src3/simulate_replication.py` is recorded in
+`reports3/multiseed_sim_diff.md`.
+
 Generate a calibrated synthetic markdown-pricing log for fresh bakery products.
 
 Design
@@ -21,10 +33,19 @@ import json
 import numpy as np
 import pandas as pd
 
-RNG_SEED = 20250601
-OUT_CSV = "data/processed/bakery_pricing_log_seed20250601.csv"
-OUT_PARAMS = "experiments3/results/sim_params_seed20250601.json"
-OUT_SUMMARY = "experiments3/results/sim_summary_seed20250601.json"
+import sys as _sys
+from pathlib import Path as _Path
+
+if len(_sys.argv) < 2:
+    raise SystemExit("usage: python src3/simulate_multiseed.py <seed>")
+RNG_SEED = int(_sys.argv[1])
+OUT_CSV = f"data/processed/multiseed/log_seed{RNG_SEED}.csv"
+OUT_PARAMS = f"experiments3/results/multiseed/sim_params_seed{RNG_SEED}.json"
+OUT_SUMMARY = f"experiments3/results/multiseed/sim_summary_seed{RNG_SEED}.json"
+
+# guard: this copy must never write to the frozen confirmation data B
+if _Path(OUT_CSV).resolve() == _Path("data/processed/bakery_pricing_log_seed20250601.csv").resolve():
+    raise SystemExit("refusing to overwrite frozen data B")
 
 rng = np.random.default_rng(RNG_SEED)
 
```
