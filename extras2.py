import json, numpy as np
from multiprocessing import Pool
from cloudlb import *
BASE = dict(n_tasks=100, n_vms=20, pop=30, iters=200, env_seed=42)
LARGE = dict(BASE, n_tasks=500, n_vms=50)
def run_rand(env, seed, evals):
    rng = np.random.default_rng(seed); best = 9.0; bx = None
    for _ in range(evals // env.pop):
        X = env.init(rng); f = env.fitness(X); i = f.argmin()
        if f[i] < best: best, bx = f[i], X[i].copy()
    return bx, best
def run_ga_gen(env, seed, iters):
    # generational GA: offspring replace the whole population (no mu+lambda survival); best-so-far tracked
    rng = np.random.default_rng(seed); X = env.init(rng); f = env.fitness(X); best = f.min(); bx = X[f.argmin()].copy()
    for t in range(iters):
        P = X.shape[0]; off = np.zeros_like(X)
        for i in range(P):
            c = rng.choice(P, 3, replace=False); p1 = X[c[np.argmin(f[c])]]
            c = rng.choice(P, 3, replace=False); p2 = X[c[np.argmin(f[c])]]
            if rng.random() < 0.8:
                al = rng.random(env.n); ch = al * p1 + (1 - al) * p2
            else: ch = p1.copy()
            mk = rng.random(env.n) < 0.02; ch[mk] += rng.normal(0, 1.5, mk.sum()); off[i] = ch
        X = env.clip(off); f = env.fitness(X)
        if f.min() < best: best, bx = f.min(), X[f.argmin()].copy()
    return bx, best
def job(a):
    cfg, name, run = a; kw = BASE if cfg == "base" else LARGE
    env = Env(**dict(kw, weights="A")); seed = seed_for(name, run)
    x, f = (run_rand(env, seed, 6000) if name == "Random" else run_ga_gen(env, seed, 200))
    m = {k: float(v[0]) for k, v in env.metrics(x).items()}; m.update(Fitness=float(f), Config=cfg, Algorithm=name, Run=run); return m
if __name__ == "__main__":
    jobs = [(c, n, r) for c in ("base", "large") for n in ("Random", "GA-generational") for r in range(30)]
    with Pool(2) as p: res = p.map(job, jobs)
    json.dump(res, open("extras2.json", "w"))
    import pandas as pd
    d = pd.DataFrame(res); print(d.groupby(["Config", "Algorithm"])[["Fitness", "Makespan", "LBI"]].agg(["mean", "std"]).round(4))
    # GWO large: how many VMs are used?
    from cloudlb import run_gwo
    env = Env(**dict(LARGE, weights="A")); x, f = run_gwo(env, seed_for("GWO", 0), 200)
    a = np.floor(env.clip(x)).astype(int); cnt = np.bincount(a, minlength=50)
    print("GWO large: distinct VMs used", (cnt > 0).sum(), "max tasks on one VM", cnt.max(), "fitness", f)
    env = Env(**dict(LARGE, weights="A")); x, f = run_ga(env, seed_for("GA", 0), 200); a = np.floor(env.clip(x)).astype(int); cnt = np.bincount(a, minlength=50); print("GA large distinct", (cnt>0).sum(), cnt.max())
    # GWO large: mean position of leader vector
    print("GWO leader mean/std of coordinate:", float(x.mean()), float(x.std()))
