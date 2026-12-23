"""Redraw the original 3-panel comparison from archived post-freeze tables.

Keeps the numerical Pareto and structural checklist results. Equal-size markers
replace the incomparable complexity bubbles. C1-C4 are structural features,
not a validated interpretability score. Creates only new files, no model fit.
Run: python -m src4.make_pareto_incremental
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/"experiments4/results"
FIG=ROOT/"paper4/figures"
MODELS=["OLS","NW","LL","GAM","LightGBM"]
COLORS={"OLS":"#7f7f7f","NW":"#56B4E9","LL":"#009E73","GAM":"#0072B2","LightGBM":"#D55E00"}
met=pd.read_csv(RES/"pareto_metrics.csv")
sc=pd.read_csv(RES/"interpretability_scorecard.csv")
front=pd.read_csv(RES/"pareto_frontier.csv")
# Preserve original 0/1 checklist values but clarify their meaning/evidence.
sc["scope"]="Model-form checklist, not general interpretability or actual validation"
sc["criterion_en"]=sc["criterion"].map({"C1":"Native per-variable effect","C2":"Per-term uncertainty available","C3":"Additive link-scale decomposition","C4":"No term interactions"})
def set_value(m,c,col,v):
    sc.loc[(sc.model==m)&(sc.criterion==c),col]=v
sc.loc[sc.criterion=="C2","meaning"]="原生逐变量效应可提供区间（按模型形式；未必本次导出）"
sc.loc[sc.criterion=="C3","meaning"]="连接函数尺度可按变量分解"
sc.loc[sc.criterion=="C4","meaning"]="拟合函数中变量最高交互阶数为1；不代表更易解释"
set_value("OLS","C2","evidence","普通最小二乘标准误需基于假设另行计算，本次未导出系数区间")
set_value("GAM","C2","evidence","partial_effects.csv 的 lo/hi 描述性逐点带；固定基准点估计，非完备比值置信区间")
set_value("GAM","C3","evidence","在对数均值（连接函数）尺度，预测由九个加性项与截距相加")
for m in ["NW","LL"]:
    set_value(m,"C3","evidence", ("局部分块核加权平均；成分是邻居而非逐变量效应，ESS是有效样本量、非实际邻居个数" if m=="NW" else "局部线性加权回归；原始核权重ESS不是最终预测权重，不等于邻居个数"))
    set_value(m,"C4","evidence","SKU×时段分块内在折扣和库存两维联合局部化；无逐变量全局可加结构约束")
assert (sc.groupby("model").satisfied.sum().reindex(MODELS).to_numpy()==[4,0,0,4,0]).all()
sc.to_csv(RES/"supplement_structure_checklist.csv",index=False,encoding="utf-8-sig")
met["feature_count"]=met.model.map(sc.groupby("model").satisfied.sum())
plt.rcParams.update({"font.size":9,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,
 "axes.spines.top":False,"axes.spines.right":False})
# Compact but readable layout, preserving all original three panels.
fig,ax=plt.subplot_mosaic([["a","b"],["c","c"]],figsize=(7.8,5.0),dpi=300,
    layout="constrained",gridspec_kw={"height_ratios":[1.8,1.0]})
offs_a={"OLS":(0,9),"NW":(6,8),"LL":(8,-13),"GAM":(-8,-12),"LightGBM":(-8,8)}
offs_b={"OLS":(0,-13),"NW":(8,9),"LL":(3,-13),"GAM":(0,-13),"LightGBM":(0,9)}
for key,ycol,title,ylabel,offset in [
 ("a","abs_bias_a04","(a) MAE vs deep-discount bias","Absolute bias at 0.4 (units)",offs_a),
 ("b","feature_count","(b) MAE vs structural checklist","Structural features met (0–4)",offs_b)]:
    a=ax[key]
    for r in met.itertuples():
        y=getattr(r,ycol)
        xe=[[r.MAE-r.MAE_lo],[r.MAE_hi-r.MAE]]
        args={"xerr":xe,"fmt":"none","ecolor":COLORS[r.model],"alpha":.5,"capsize":2,"zorder":1}
        if key=="a":
            args["yerr"]=[[y-r.abs_bias_a04_lo],[r.abs_bias_a04_hi-y]]
        a.errorbar(r.MAE,y,**args)
        a.scatter(r.MAE,y,s=57,color=COLORS[r.model],edgecolor="white",linewidth=.7,zorder=3)
        a.annotate(r.model,(r.MAE,y),xytext=offset[r.model],textcoords="offset points",ha="center",fontsize=8,zorder=4)
    a.set_title(title,loc="left",fontsize=9,fontweight="medium")
    a.set_xlabel("Overall test MAE (units/slot)")
    a.set_ylabel(ylabel)
    a.set_xlim(2.08,2.78); a.grid(alpha=.22,linewidth=.6); a.set_axisbelow(True)
    if key=="a":
        fs=front.iloc[0].non_dominated.split("|")
        f=met[met.model.isin(fs)].sort_values("MAE")
        a.plot(f.MAE,f.abs_bias_a04,ls="--",color="#444",lw=.9,zorder=2)
        a.set_ylim(-1.45,17.1);a.set_yticks([0,2.5,5,7.5,10,12.5,15])
    else:
        a.set_ylim(-.65,4.65);a.set_yticks(range(5))
a=ax["c"]
lookup=sc.set_index(["criterion","model"]).satisfied
rows=[("C1","Native per-variable effect"),("C2","Per-term uncertainty available*"),("C3","Additive link-scale decomposition"),("C4","No term interactions")]
for i,(c,_) in enumerate(rows):
    for j,m in enumerate(MODELS):
        ok=bool(lookup.loc[(c,m)])
        a.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=COLORS[m] if ok else "#ECEFF1",edgecolor="white",lw=1.5))
        a.text(j,i,"Yes" if ok else "—",ha="center",va="center",color="white" if ok else "#777",fontsize=8)
a.set_xlim(-.5,len(MODELS)-.5);a.set_ylim(len(rows)-.5,-.5)
a.set_yticks(range(len(rows)),[f"{c}  {txt}" for c,txt in rows],fontsize=8)
a.set_xticks(range(len(MODELS)),[f"{m}  {int(sc[sc.model==m].satisfied.sum())}/4" for m in MODELS],fontsize=8)
a.tick_params(length=0)
for spine in a.spines.values():spine.set_visible(False)
a.set_title("(c) Structural checklist — not a general interpretability score",loc="left",fontsize=9,fontweight="medium")
a.set_xlabel("* Model form; OLS intervals were not exported.",fontsize=8)
FIG.mkdir(parents=True,exist_ok=True)
fig.savefig(FIG/"fig_pareto_incremental.png",bbox_inches="tight")
plt.close(fig)
print("Verified checklist unchanged; saved revised 3-panel figure and supplementary structural checklist.")
