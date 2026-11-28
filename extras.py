import json, sys
from multiprocessing import Pool
from cloudlb import *
import cloudlb
BASE = dict(n_tasks=100, n_vms=20, pop=30, iters=200, env_seed=42, weights="A")
def job(a):
    tag, run = a
    env = Env(**BASE); seed = seed_for("PSO-SA" if tag.startswith("T0") else "GA-GWO", run)
    t0 = time.perf_counter()
    if tag.startswith("T0="):
        T0 = float(tag[3:]); x, f = run_pso_sa(env, seed, 200, T0=T0)
    elif tag == "GAGWO_views":
        x, f = run_ga_gwo(env, seed_for("GA-GWO", run), 200, copy_leaders=False)
    elif tag == "GAGWO_copies":
        x, f = run_ga_gwo(env, seed_for("GA-GWO", run), 200, copy_leaders=True)
    return dict(Tag=tag, Run=run, Fitness=float(f), Seconds=time.perf_counter() - t0)
if __name__ == "__main__":
    tags = ["T0=100", "T0=1", "T0=0.1", "T0=0.01", "T0=0.001", "GAGWO_views", "GAGWO_copies"]
    jobs = [(t, r) for t in tags for r in range(30)]
    with Pool(2) as p, open("extras.jsonl", "w") as f:
        for r in p.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n")
