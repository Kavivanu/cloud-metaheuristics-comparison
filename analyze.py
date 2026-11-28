import json, numpy as np, pandas as pd, itertools, scipy.io as sio, glob
from scipy import stats
from cloudlb import *
d = pd.DataFrame([json.loads(l) for l in open('results.jsonl')])
x = pd.DataFrame([json.loads(l) for l in open('extras.jsonl')])
ORDER = ["PSO","GA","ACO","GWO","WOA","SA","GA-GWO","PSO-SA","ACO-WOA"]
out = {}
M = ["Makespan","Energy","LBI","SLA","VMMigration","ResourceUtil","Throughput","AvgCompletion","Fitness"]
# --- Table: mean±sd per config
for cfg in d.Config.unique():
    g = d[d.Config==cfg].groupby('Algorithm')[M+["Seconds","Evals"]].agg(['mean','std'])
    out[cfg] = {a: {m: [float(g.loc[a,(m,'mean')]), float(g.loc[a,(m,'std')])] for m in M+["Seconds","Evals"]} for a in ORDER}
# --- pairwise MWU + Holm + Cohen d for each config
def holm(p):
    p=np.array(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for k,i in enumerate(o):
        run=max(run,(m-k)*p[i]); adj[i]=min(1,run)
    return adj
pw = {}
for cfg in d.Config.unique():
    rows=[]
    for a,b in itertools.combinations(ORDER,2):
        fa=d[(d.Config==cfg)&(d.Algorithm==a)].sort_values('Run').Fitness.values
        fb=d[(d.Config==cfg)&(d.Algorithm==b)].sort_values('Run').Fitness.values
        u,p=stats.mannwhitneyu(fa,fb,alternative='two-sided')
        sp=np.sqrt(((len(fa)-1)*fa.var(ddof=1)+(len(fb)-1)*fb.var(ddof=1))/(len(fa)+len(fb)-2))
        rows.append(dict(a=a,b=b,p=p,d=(fa.mean()-fb.mean())/sp if sp>0 else 0.0))
    adj=holm([r['p'] for r in rows])
    for r,ap in zip(rows,adj): r['p_holm']=float(ap)
    pw[cfg]=rows
out['pairwise']=pw
# --- rank tables
means = d.pivot_table(index='Algorithm',columns='Config',values='Fitness',aggfunc='mean').loc[ORDER]
ranks = means.rank(axis=0)
out['means']=means.round(4).to_dict(); out['ranks']=ranks.to_dict()
# weight-sensitivity: Kendall tau between A,B,C rankings (base and large)
tau={}
for sc in ['base','large']:
    for a,b in [('A','B'),('A','C'),('B','C')]:
        t,_=stats.kendalltau(means[f'{sc}_{a}'],means[f'{sc}_{b}']); tau[f'{sc}_{a}-{b}']=float(t)
out['tau']=tau
# post-hoc random-weight re-scoring (200 Dirichlet weight vectors) on base_A runs: which algorithm is best, mean rank
env=Env(100,20,"A")
rng=np.random.default_rng(42); W=rng.dirichlet(np.ones(4),200)
rk=[]; win=np.zeros(len(ORDER)); 
sub=d[d.Config=='base_A']
def comp(sub,env,w):
    return w[0]*sub.Makespan/env.Mref+w[1]*sub.Energy/env.Eref+w[2]*sub.SLA/100+w[3]*(1-sub.LBI)
mr=np.zeros(len(ORDER))
for w in W:
    s=comp(sub,env,w); m=s.groupby(sub.Algorithm).mean().loc[ORDER]; r=m.rank().values; mr+=r; win[np.argmin(m.values)]+=1
out['randw']={'mean_rank':dict(zip(ORDER,(mr/len(W)).tolist())),'wins':dict(zip(ORDER,win.tolist()))}
# --- per-config gap to GA (%)
gap=(means.div(means.loc['GA'])-1)*100
out['gap_to_GA']=gap.round(2).to_dict()
# --- ablation
ab={}
def mean_sd(cfg,a):
    v=d[(d.Config==cfg)&(d.Algorithm==a)].Fitness; return [float(v.mean()),float(v.std())]
for hyb,(c1,c2) in {"GA-GWO":("GA","GWO"),"PSO-SA":("PSO","SA"),"ACO-WOA":("ACO","WOA")}.items():
    for cfg in ['base_A','large_A']:
        ab[f'{hyb}|{cfg}']={c1:mean_sd(cfg,c1),c2:mean_sd(cfg,c2),hyb:mean_sd(cfg,hyb)}
        # p-values hybrid vs each component
        for c in (c1,c2):
            fa=d[(d.Config==cfg)&(d.Algorithm==hyb)].sort_values('Run').Fitness.values
            fb=d[(d.Config==cfg)&(d.Algorithm==c)].sort_values('Run').Fitness.values
            ab[f'{hyb}|{cfg}'][f'p_vs_{c}']=float(stats.mannwhitneyu(fa,fb)[1])
out['ablation']=ab
# --- T0 diagnostic and GA-GWO bug
t=x.groupby('Tag').Fitness.agg(['mean','std']); out['T0']=t.to_dict('index')
# --- MATLAB cross-check (synthetic 5 algs)
m=sio.loadmat('results_5algo_matlab.mat')  # MATLAB results file; keep it in this folder
names=[str(n[0]) if hasattr(n,'__len__') else str(n) for n in m['algoNames'][0]]
mf=m['allFitness'].mean(1); sdf=m['allFitness'].std(1,ddof=1)
out['matlab']={'names':names,'mean':mf.tolist(),'sd':sdf.tolist()}
json.dump(out,open('analysis.json','w'),indent=1,default=float)
print(names, mf.round(4))
print(pd.DataFrame(out['tau'],index=[0]).round(3).T)
print(out['randw'])
print(pd.DataFrame(out['gap_to_GA']).round(1).to_string())
for k,v in ab.items(): print(k,{a:(round(b[0],4) if isinstance(b,list) else round(b,4)) for a,b in v.items()})
for r in pw['base_A']:
    if r['p_holm']>0.05: print('ns',r['a'],r['b'],round(r['p_holm'],3),round(r['d'],2))
