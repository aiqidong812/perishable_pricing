"""Post-freeze accounting and error diagnostics; no refitting or test selection.

Run from repository root: python src4/revision_analysis.py
Reads existing CSVs; writes new supplementary results and figures only.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument("--source", default=str(Path(__file__).resolve().parents[1]))
parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1]))
args=parser.parse_args()
root=Path(args.source)
out=Path(args.out)
res=root/"experiments4/results"
dst=out/"experiments4/results"
fig=out/"paper4/figures"
dst.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)

p=pd.read_csv(res/"test_predictions.csv")
metrics=pd.read_csv(res/"test_metrics.csv").set_index("model")
assert len(p)==2705 and not p.duplicated(["date","store_id","sku_id","slot_id"]).any()
for model in metrics.index:
    err=p["pred_"+model]-p.demand_realized
    assert np.isclose(err.abs().mean(),metrics.loc[model,"MAE"])
    assert np.isclose(np.sqrt((err**2).mean()),metrics.loc[model,"RMSE"])

d=pd.read_csv(root/"data/processed/bakery_pricing_log.csv")
N=int(d[(d.split=="test") & (d.slot_id==1)].inventory_start.sum())
replay=pd.read_csv(res/"gam_replay_results.csv").set_index("policy")
assert N==15201
assert np.allclose(replay.revenue-replay.profit,replay.implied_cost,atol=.11)
assert replay.implied_cost.nunique()==1
# Report sold-quantity range implied by the four-decimal reported waste rate.
for pol,r in replay.iterrows():
    waste=[w for w in range(N+1) if round(w/N,4)==r.waste_rate]
    assert waste
    lo,hi=N-max(waste),N-min(waste)
    Q=N*(1-r.waste_rate)
    replay.loc[pol,"sold_min"]=lo
    replay.loc[pol,"sold_max"]=hi
    replay.loc[pol,"sold_approx"]=Q
    replay.loc[pol,"realized_price_approx"]=r.revenue/Q
    replay.loc[pol,"realized_price_min"]=r.revenue/hi
    replay.loc[pol,"realized_price_max"]=r.revenue/lo
replay.to_csv(dst/"supplement_replay_quantity_price.csv",encoding="utf-8-sig")
comparisons=[
    ("myopic_gam","guardrail_gam","GAM: add guardrail"),
    ("myopic_lgbm","guardrail_lgbm","LightGBM: add guardrail"),
    ("guardrail_lgbm","guardrail_gam","Guardrail: GAM vs LightGBM"),
    ("guardrail_gam","tiered_rule","Tiered rule vs guardrail GAM")]
rows=[]
for base,new,label in comparisons:
    a,b=replay.loc[base],replay.loc[new]
    q0,q1=a.sold_approx,b.sold_approx
    p0,p1=a.realized_price_approx,b.realized_price_approx
    qe=(q1-q0)*(p0+p1)/2
    pe=(p1-p0)*(q0+q1)/2
    net=b.profit-a.profit
    assert np.isclose(qe+pe,net,atol=.11)
    rows.append(dict(base=base,comparison=new,label=label,quantity_effect=qe,price_mix_effect=pe,net_profit_difference=net))
decomp=pd.DataFrame(rows)
decomp.to_csv(dst/"supplement_replay_decomposition.csv",index=False,encoding="utf-8-sig")
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig1,ax=plt.subplots(figsize=(8.3,3.5),layout="constrained")
y=np.arange(len(decomp))
ax.barh(y-.17,decomp.quantity_effect/1000,height=.28,color="#3D79A7",label="Sales quantity")
ax.barh(y+.17,decomp.price_mix_effect/1000,height=.28,color="#D28A40",label="Realized unit revenue (price/mix)")
ax.scatter(decomp.net_profit_difference/1000,y,marker="D",s=38,c="#202020",zorder=3,label="Net profit difference")
ax.axvline(0,color="#444",lw=.8)
ax.set_yticks(y,labels=decomp.label);ax.invert_yaxis()
ax.set_xlabel("Contribution (thousand yuan)");ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
ax.legend(loc="lower right",fontsize=8,frameon=False);ax.set_title("Replay profit accounting: quantity and realized unit revenue",loc="left")
fig1.savefig(fig/"fig_replay_decomposition.png",dpi=250,bbox_inches="tight");plt.close(fig1)

# Residual diagnostics directly verify where the MSE difference arises.
g=p.copy()
for m in ("GAM","LightGBM"):
    g[f"ae_{m}"]=(g[f"pred_{m}"]-g.demand_realized).abs()
g["mae_delta"]=g.ae_GAM-g.ae_LightGBM
g["mse_delta"]=g.ae_GAM**2-g.ae_LightGBM**2
by=g.groupby("discount_rate").agg(n=("mae_delta","size"),MAE_delta=("mae_delta","mean"),MAE_sum=("mae_delta","sum"),MSE_sum=("mse_delta","sum"))
by["overall_MAE_contribution"]=by.MAE_sum/len(g)
by["overall_MSE_contribution"]=by.MSE_sum/len(g)
by.to_csv(dst/"supplement_error_decomposition.csv",encoding="utf-8-sig")
print("Verified frozen MAE, RMSE and accounting.")
print(decomp.to_string(index=False))
print(by.to_string())
