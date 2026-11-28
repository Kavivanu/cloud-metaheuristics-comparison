import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":9,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8})
d=pd.DataFrame([json.loads(l) for l in open('results.jsonl')]); x=pd.DataFrame([json.loads(l) for l in open('extras.jsonl')])
import os; O="figures/"; os.makedirs(O, exist_ok=True)
single={"PSO","GA","ACO","GWO","WOA","SA"}
def save(f,n): f.savefig(O+n,dpi=300,bbox_inches="tight"); plt.close(f)
b=d[d.Config=="base_A"]; m=b.groupby("Algorithm").Fitness.agg(["mean","std"]).sort_values("mean")
# Fig 1 bars
f,a=plt.subplots(figsize=(3.4,2.7))
cols=["#d0d0d0" if n in single else "#6e6e6e" for n in m.index]
a.barh(m.index[::-1],m["mean"][::-1],xerr=m["std"][::-1],color=cols[::-1],edgecolor="k",lw=.5,capsize=2)
a.set_xlim(0.30,0.37); a.set_xlabel("Mean composite fitness (lower is better)")
for i,(n,v) in enumerate(zip(m.index[::-1],m["mean"][::-1])): a.text(0.3005,i,f"{v:.4f}",va="center",fontsize=8,color=("k" if n in single else "w"))
from matplotlib.patches import Patch
a.legend(handles=[Patch(fc="#d0d0d0",ec="k",label="Single algorithm"),Patch(fc="#6e6e6e",ec="k",label="Hybrid")],loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2,frameon=False)
save(f,"fig_bar.png")
# Fig 2 box
f,a=plt.subplots(figsize=(3.4,2.7)); order=list(m.index)
bp=a.boxplot([b[b.Algorithm==n].Fitness for n in order],tick_labels=order,patch_artist=True,medianprops=dict(color="k"),flierprops=dict(markersize=2))
for p,n in zip(bp["boxes"],order): p.set_facecolor("#d0d0d0" if n in single else "#6e6e6e")
a.set_ylabel("Composite fitness over 30 runs"); plt.setp(a.get_xticklabels(),rotation=45,ha="right"); save(f,"fig_box.png")
# Fig 3 rank heatmap
cfgs=["base_A","base_B","base_C","large_A","large_B","large_C","skewed_A","bimodal_A","eqbudget_A"]
lab=["Base A","Base B","Base C","Large A","Large B","Large C","Skewed","Bimodal","Equal budget"]
mm=d.pivot_table(index="Algorithm",columns="Config",values="Fitness",aggfunc="mean")[cfgs]; rk=mm.rank(axis=0)
rk=rk.loc[rk.mean(axis=1).sort_values().index]
f,a=plt.subplots(figsize=(3.5,2.9)); im=a.imshow(rk.values,cmap="Greys_r",vmin=1,vmax=9)
a.set_xticks(range(9)); a.set_xticklabels(lab,rotation=60,ha="right"); a.set_yticks(range(9)); a.set_yticklabels(rk.index)
for i in range(9):
    for j in range(9): a.text(j,i,f"{int(rk.values[i,j])}",ha="center",va="center",fontsize=8,color="k" if rk.values[i,j]>5 else "w")
cb=f.colorbar(im,fraction=0.046,pad=0.03); cb.set_label("Rank (1 = best)"); save(f,"fig_rank.png")
# Fig 4 T0
t=x[x.Tag.str.startswith("T0")].copy(); t["T0"]=t.Tag.str[3:].astype(float); g=t.groupby("T0").Fitness.agg(["mean","std"]).sort_index()
f,a=plt.subplots(figsize=(3.4,2.5)); a.errorbar(g.index,g["mean"],yerr=g["std"],fmt="s-",color="k",ms=4,capsize=2,label="PSO-SA")
pso=b[b.Algorithm=="PSO"].Fitness.mean(); sa=b[b.Algorithm=="SA"].Fitness.mean()
a.axhline(pso,ls="--",color="#555",lw=1,label=f"PSO alone ({pso:.4f})"); a.axhline(sa,ls=":",color="#555",lw=1,label=f"SA alone ({sa:.4f})")
a.set_xscale("log"); a.set_xlabel("Initial temperature of PSO-SA"); a.set_ylabel("Mean composite fitness"); a.set_ylim(0.325,0.355); a.legend(frameon=False,loc="upper left"); save(f,"fig_t0.png")
# Fig 5 gap to GA by scenario
gap=(mm.div(mm.loc["GA"])-1)*100; gap=gap.drop("GA")
f,a=plt.subplots(figsize=(7.0,2.6)); w=0.1; algs=list(gap.mean(axis=1).sort_values().index); sh=["//","\\\\","xx","..","--","++","oo","**"]
for i,n in enumerate(algs):
    a.bar(np.arange(9)+i*w,gap.loc[n],w,label=n,color=str(0.85-0.09*i),edgecolor="k",lw=.4)
a.set_xticks(np.arange(9)+w*3.5); a.set_xticklabels(lab,rotation=0,fontsize=8); a.set_ylabel("Fitness gap to GA (%)"); a.set_ylim(0,24); a.legend(ncol=4,frameon=False,fontsize=8,loc="upper left"); save(f,"fig_gap.png")
