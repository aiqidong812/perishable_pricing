"""Descriptive diagnostics for the frozen B test predictions (no refitting)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
p = ROOT / "experiments3" / "results" / "test_predictions.csv"
outp = ROOT / "experiments3" / "results" / "test_diagnostics.json"
d = pd.read_csv(p, encoding="utf-8-sig")
d["e_nw"] = (d.pred_nw - d.demand_realized).abs()
d["e_ll"] = (d.pred_ll - d.demand_realized).abs()
d["a"] = d.discount_rate
out = {}
for name, m in [("a04", d.a == 0.4), ("boundary", d.a <= 0.5), ("a05", d.a == 0.5),
                ("a06", d.a == 0.6), ("a56", d.a.isin([0.5, 0.6])), ("interior", d.a >= 0.7)]:
    s = d[m]
    corr_nw = float(np.corrcoef(s.ess_nw, s.e_nw)[0, 1]) if len(s) > 2 else None
    corr_ll = float(np.corrcoef(s.ess_ll, s.e_ll)[0, 1]) if len(s) > 2 else None
    out[name] = {"n": int(len(s)), "mae_nw": float(s.e_nw.mean()), "mae_ll": float(s.e_ll.mean()),
                 "ess_nw_med": float(s.ess_nw.median()), "ess_ll_med": float(s.ess_ll.median()),
                 "ll_better_rows": int((s.e_ll < s.e_nw).sum()), "nw_better_rows": int((s.e_nw < s.e_ll).sum()),
                 "corr_ess_err_nw": corr_nw, "corr_ess_err_ll": corr_ll}
per_day = d[d.a == 0.4].groupby("date").agg(n=("e_nw", "size"), mae_nw=("e_nw", "mean"),
                                            mae_ll=("e_ll", "mean"))
out["a04_per_day"] = per_day.round(4).reset_index().to_dict("records")
out["fallback"] = {"nw": int(d.fallback_nw.sum()), "ll": int(d.fallback_ll.sum())}
outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "a04_per_day"}, ensure_ascii=False, indent=2))
