import sys, json, os
from multiprocessing import Pool
from cloudlb import *
BASE = dict(n_tasks=100, n_vms=20, pop=30, iters=200, env_seed=42)
LARGE = dict(BASE, n_tasks=500, n_vms=50)
CONFIGS = {
 "base_A": (dict(BASE, weights="A"), None), "base_B": (dict(BASE, weights="B"), None), "base_C": (dict(BASE, weights="C"), None),
 "skewed_A": (dict(BASE, weights="A", workload="skewed"), None), "bimodal_A": (dict(BASE, weights="A", workload="bimodal"), None),
 "eqbudget_A": (dict(BASE, weights="A"), 12000),
 "large_A": (dict(LARGE, weights="A"), None), "large_B": (dict(LARGE, weights="B"), None), "large_C": (dict(LARGE, weights="C"), None)}
RUNS = 30
OUT = "results.jsonl"
def job(a):
    cfg, name, run = a
    kw, bud = CONFIGS[cfg]
    r = run_one(name, kw, run, bud); r["Config"] = cfg; return r
if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l); done.add((d["Config"], d["Algorithm"], d["Run"]))
    jobs = [(c, n, r) for c in sys.argv[1:] for r in range(RUNS) for n in ALGORITHMS if (c, n, r) not in done]
    with Pool(2) as p, open(OUT, "a") as f:
        for r in p.imap_unordered(job, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n"); f.flush()
