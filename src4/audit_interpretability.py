"""B7: audit the self-defined readability scorecard without editing the paper.

The frozen scorecard is a structural checklist, not a validated
interpretability scale.  This script separates (a) native model-form
artifacts from (b) calibrated intervals and (c) post-hoc explainability.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments4" / "results"
OUT = RES / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    src = pd.read_csv(RES / "interpretability_scorecard.csv", encoding="utf-8-sig")
    rows = []
    for _, r in src.iterrows():
        cid, model = r["criterion"], r["model"]
        native = int(r["satisfied"])
        interval_exported = 0
        interval_calibrated = 0
        post_hoc = 0
        limitation = ""
        if cid == "C2":
            interval_exported = 1 if model == "GAM" else 0
            # The frozen GAM band is a fixed-baseline ratio band and is not
            # corrected for overdispersion; OLS intervals were not exported.
            interval_calibrated = 0
            if model == "GAM":
                limitation = "fixed-baseline ratio band, not overdispersion-corrected"
            elif model == "OLS":
                limitation = "standard errors available in principle but not exported in the frozen run"
            else:
                limitation = "no native per-effect interval"
        if model == "LightGBM":
            post_hoc = 1
            limitation = "native artifacts absent in the frozen pipeline; SHAP/PDP not run, not a claim of impossibility"
        if model in ("NW", "LL"):
            post_hoc = 1
            limitation = "no native per-variable effect; local-neighbour explanation is not a per-variable decomposition"
        rows.append({
            "criterion": cid, "criterion_en": r["criterion_en"], "model": model,
            "native_form_support": native,
            "interval_exported": interval_exported,
            "interval_calibrated": interval_calibrated,
            "post_hoc_explainability_available": post_hoc,
            "structural_score_4": native,
            "evidence": r["evidence"],
            "limitation": limitation,
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "interpretability_scorecard_v2.csv", index=False, encoding="utf-8-sig")
    structural = out.groupby("model")["native_form_support"].sum().to_dict()
    calibrated = out.groupby("model")["interval_calibrated"].sum().to_dict()
    summary = {
        "note": "structural_score is the original self-defined native-form checklist; it is not a validated interpretability scale",
        "structural_score": structural,
        "calibrated_interval_score": calibrated,
        "C2_caveat": "GAM bands are fixed-baseline ratio bands and are not overdispersion-corrected; OLS intervals were not exported",
        "zero_score_meaning": "LightGBM/NW/LL do not natively expose these artifacts; post-hoc SHAP/PDP was not run, so 0/4 is not 'uninterpretable'",
        "three_layers": {
            "model_structure": "what the fitted model itself exposes (terms, additive contributions, native intervals)",
            "statistical_association": "conditional associations supported by the fitted model and its uncertainty; not causal elasticities",
            "causal_business_decision": "price/profit/inventory decisions require identification and decision-value evidence beyond the conditional curve",
        },
    }
    (OUT / "interpretability_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out[["criterion", "model", "native_form_support", "interval_exported",
               "interval_calibrated", "post_hoc_explainability_available", "limitation"]].to_string(index=False))
    print("\n", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
