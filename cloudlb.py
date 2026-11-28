"""Cloud task-scheduling simulator + nine metaheuristics (PSO, GA, ACO, GWO, WOA, SA, GA-GWO, PSO-SA, ACO-WOA).
Same encoding, bounds, population, iterations and seeds for every algorithm."""
import time
import numpy as np

W_SETS = {"A": (0.35, 0.25, 0.30, 0.10), "B": (0.30, 0.30, 0.30, 0.10), "C": (0.25, 0.25, 0.35, 0.15)}


def stable_hash(s):
    h = 0
    for c in s:
        h = (h * 131 + ord(c)) % 100000
    return h


def seed_for(name, run):
    return 1000 * (run + 1) + stable_hash(name) % 997


class Env:
    def __init__(self, n_tasks=100, n_vms=20, weights="A", workload="uniform", env_seed=42, pop=30, iters=200):
        r = np.random.default_rng(env_seed)
        self.n, self.m, self.pop, self.iters = n_tasks, n_vms, pop, iters
        self.C = r.uniform(500, 1500, n_vms)
        self.Pmax = r.uniform(150, 300, n_vms)
        self.Pidle = 0.6 * self.Pmax
        if workload == "uniform":
            self.L = r.uniform(2000, 8000, n_tasks)
        elif workload == "skewed":
            self.L = np.clip(r.lognormal(8.3, 0.8, n_tasks), 500, 60000)
        elif workload == "bimodal":
            big = r.random(n_tasks) < 0.15
            self.L = np.where(big, r.uniform(20000, 30000, n_tasks), r.uniform(1000, 3000, n_tasks))
        else:
            raise ValueError(workload)
        self.D = self.L / self.C.mean() * 1.6
        self.w = W_SETS[weights] if isinstance(weights, str) else weights
        self.Mref = self.L.sum() / self.C.min()
        self.Eref = self.Pmax.sum() * self.Mref / 1000.0
        self.lo, self.hi = 0.0, n_vms - 1e-6
        self.evals = 0

    def clip(self, X):
        return np.clip(X, self.lo, self.hi)

    def metrics(self, X):
        X = np.atleast_2d(X)
        P = X.shape[0]
        A = np.floor(self.clip(X)).astype(int)
        idx = (A + np.arange(P)[:, None] * self.m).ravel()
        load = np.bincount(idx, weights=np.tile(self.L, P), minlength=P * self.m).reshape(P, self.m)
        t = load / self.C
        mk = t.max(1)
        en = (self.Pmax * t + self.Pidle * (mk[:, None] - t)).sum(1) / 1000.0
        mean = t.mean(1)
        lbi = np.clip(1 - np.where(mean > 0, t.std(1) / mean, 0), 0, 1)
        comp = np.take_along_axis(t, A, 1)
        sla = (comp > self.D).mean(1) * 100
        over = (t > 1.2 * mean[:, None]).sum(1)
        mig = over * 0.03 + 0.01 * t.std(1) / (mean + 1e-9)
        return dict(Makespan=mk, Energy=en, LBI=lbi, SLA=sla, VMMigration=mig,
                    ResourceUtil=mean / mk * 100, Throughput=self.n / mk, AvgCompletion=comp.mean(1))

    def fitness(self, X):
        X = np.atleast_2d(X)
        self.evals += X.shape[0]
        m = self.metrics(X)
        w = self.w
        return (w[0] * m["Makespan"] / self.Mref + w[1] * m["Energy"] / self.Eref
                + w[2] * m["SLA"] / 100 + w[3] * (1 - m["LBI"]))

    def init(self, rng, n=None):
        return rng.uniform(self.lo, self.hi, size=(n or self.pop, self.n))


# ---------- shared moves ----------
def woa_move(env, rng, X, Xbest, t, T):
    a = 2 - 2 * t / T
    Xn = X.copy()  # in-place sequential update, as in the original WOA
    X = Xn
    P = X.shape[0]
    for i in range(P):
        r1, r2 = rng.random(), rng.random()
        A, C, p = 2 * a * r1 - a, 2 * r2, rng.random()
        if p < 0.5:
            if abs(A) < 1:
                Xn[i] = Xbest - A * np.abs(C * Xbest - X[i])
            else:
                k = rng.integers(0, P)
                Xn[i] = X[k] - A * np.abs(C * X[k] - X[i])
        else:
            l = rng.uniform(-1, 1)
            Xn[i] = np.abs(Xbest - X[i]) * np.exp(l) * np.cos(2 * np.pi * l) + Xbest
    return env.clip(Xn)


def gwo_move(env, rng, X, leaders, t, T):
    a = 2 - 2 * t / T
    Xn = X.copy()
    for i in range(X.shape[0]):
        up = []
        for Ld in leaders:
            r1, r2 = rng.random(env.n), rng.random(env.n)
            up.append(Ld - (2 * a * r1 - a) * np.abs(2 * r2 * Ld - X[i]))
        Xn[i] = sum(up) / 3.0
    return env.clip(Xn)


def ga_phase(env, rng, X, fit, cr=0.8, mr=0.02, ts=3, sigma=1.5):
    P = X.shape[0]
    off = np.zeros_like(X)
    for i in range(P):
        c = rng.choice(P, ts, replace=False); p1 = X[c[np.argmin(fit[c])]]
        c = rng.choice(P, ts, replace=False); p2 = X[c[np.argmin(fit[c])]]
        if rng.random() < cr:
            al = rng.random(env.n); ch = al * p1 + (1 - al) * p2
        else:
            ch = p1.copy()
        mk = rng.random(env.n) < mr
        ch[mk] += rng.normal(0, sigma, mk.sum())
        off[i] = ch
    off = env.clip(off)
    of = env.fitness(off)
    CX, CF = np.vstack([X, off]), np.concatenate([fit, of])
    k = np.argsort(CF)[:P]
    return CX[k], CF[k]


def acor_w(k, q=0.3):
    r = np.arange(1, k + 1)
    w = np.exp(-(r - 1) ** 2 / (2 * q * q * k * k)); return w / w.sum()


def acor_build(env, rng, arch, w, n, xi=0.85):
    k = arch.shape[0]
    new = np.zeros((n, env.n))
    for i in range(n):
        l = rng.choice(k, p=w)
        s = xi / (k - 1) * np.abs(arch - arch[l]).sum(0) + 1e-6
        new[i] = arch[l] + rng.normal(0, 1, env.n) * s
    return env.clip(new)


# ---------- algorithms: each returns (best_x, best_f) ----------
def run_woa(env, seed, iters):
    rng = np.random.default_rng(seed); X = env.init(rng); f = env.fitness(X)
    i = f.argmin(); xb, fb = X[i].copy(), f[i]
    for t in range(iters):
        X = woa_move(env, rng, X, xb, t, iters); f = env.fitness(X); i = f.argmin()
        if f[i] < fb: fb, xb = f[i], X[i].copy()
    return xb, fb


def run_gwo(env, seed, iters):
    rng = np.random.default_rng(seed); X = env.init(rng); f = env.fitness(X)
    o = np.argsort(f); L = [X[o[j]].copy() for j in range(3)]; fb = f[o[0]]
    for t in range(iters):
        X = gwo_move(env, rng, X, L, t, iters); f = env.fitness(X); o = np.argsort(f)
        fb = min(fb, f[o[0]]); L = [X[o[j]].copy() for j in range(3)]
    return L[0], fb


def run_pso(env, seed, iters, w=0.7, c1=1.5, c2=1.5):
    rng = np.random.default_rng(seed); X = env.init(rng); V = np.zeros_like(X); f = env.fitness(X)
    Pb, Pf = X.copy(), f.copy(); g = Pf.argmin(); Gb, Gf = Pb[g].copy(), Pf[g]
    for t in range(iters):
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = w * V + c1 * r1 * (Pb - X) + c2 * r2 * (Gb - X)
        X = env.clip(X + V); f = env.fitness(X)
        im = f < Pf; Pb[im], Pf[im] = X[im], f[im]
        g = Pf.argmin()
        if Pf[g] < Gf: Gf, Gb = Pf[g], Pb[g].copy()
    return Gb, Gf


def run_ga(env, seed, iters):
    rng = np.random.default_rng(seed); X = env.init(rng); f = env.fitness(X)
    for t in range(iters):
        X, f = ga_phase(env, rng, X, f)
    return X[0], f[0]


def run_aco(env, seed, iters, k=20):
    rng = np.random.default_rng(seed); A = env.init(rng, k); af = env.fitness(A)
    o = np.argsort(af); A, af = A[o], af[o]; w = acor_w(k)
    for t in range(iters):
        new = acor_build(env, rng, A, w, env.pop); nf = env.fitness(new)
        CX, CF = np.vstack([A, new]), np.concatenate([af, nf]); kk = np.argsort(CF)[:k]
        A, af = CX[kk], CF[kk]
    return A[0], af[0]


def run_sa(env, seed, iters, T0=100.0, cool=0.95, steps=None):
    rng = np.random.default_rng(seed); steps = steps or iters * env.pop
    x = env.init(rng, 1)[0]; fx = env.fitness(x)[0]; xb, fb = x.copy(), fx; T = T0
    # cooling applied per block of `pop` steps so that SA gets the same number of evaluations
    for s in range(steps):
        c = env.clip(x + rng.normal(0, 1.0, env.n)); fc = env.fitness(c)[0]
        d = fc - fx
        if d < 0 or rng.random() < np.exp(-d / max(T, 1e-6)):
            x, fx = c, fc
            if fx < fb: xb, fb = x.copy(), fx
        if (s + 1) % env.pop == 0: T *= cool
    return xb, fb


def run_ga_gwo(env, seed, iters, copy_leaders=True):
    rng = np.random.default_rng(seed); X = env.init(rng); f = env.fitness(X)
    i = f.argmin(); xb, fb = X[i].copy(), f[i]
    for t in range(iters):
        X, f = ga_phase(env, rng, X, f)
        o = np.argsort(f)
        L = [X[o[j]].copy() if copy_leaders else X[o[j]] for j in range(3)]
        X = gwo_move(env, rng, X, L, t, iters); f = env.fitness(X); i = f.argmin()
        if f[i] < fb: fb, xb = f[i], X[i].copy()
    return xb, fb


def run_pso_sa(env, seed, iters, T0=100.0, cool=0.95, w=0.7, c1=1.5, c2=1.5):
    rng = np.random.default_rng(seed); X = env.init(rng); V = np.zeros_like(X); f = env.fitness(X)
    Pb, Pf = X.copy(), f.copy(); g = f.argmin(); Gb, Gf = X[g].copy(), f[g]; T = T0
    for t in range(iters):
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = w * V + c1 * r1 * (Pb - X) + c2 * r2 * (Gb - X)
        X = env.clip(X + V); f = env.fitness(X)
        im = f < Pf; Pb[im], Pf[im] = X[im], f[im]
        g = Pf.argmin()
        if Pf[g] < Gf: Gf, Gb = Pf[g], Pb[g].copy()
        c = env.clip(Gb + rng.normal(0, 1.0, env.n)); fc = env.fitness(c)[0]; d = fc - Gf
        if d < 0 or rng.random() < np.exp(-d / max(T, 1e-6)): Gb, Gf = c, fc
        T *= cool
    return Gb, Gf


def run_aco_woa(env, seed, iters, k=20):
    rng = np.random.default_rng(seed); A = env.init(rng, k); af = env.fitness(A)
    o = np.argsort(af); A, af = A[o], af[o]; w = acor_w(k); xb, fb = A[0].copy(), af[0]
    for t in range(iters):
        new = acor_build(env, rng, A, w, env.pop)
        new = woa_move(env, rng, new, xb, t, iters); nf = env.fitness(new)
        CX, CF = np.vstack([A, new]), np.concatenate([af, nf]); kk = np.argsort(CF)[:k]
        A, af = CX[kk], CF[kk]
        if af[0] < fb: fb, xb = af[0], A[0].copy()
    return xb, fb


ALGORITHMS = {"PSO": run_pso, "GA": run_ga, "ACO": run_aco, "GWO": run_gwo, "WOA": run_woa, "SA": run_sa,
              "GA-GWO": run_ga_gwo, "PSO-SA": run_pso_sa, "ACO-WOA": run_aco_woa}
EVALS_PER_ITER = {"PSO": 1, "GA": 1, "ACO": 1, "GWO": 1, "WOA": 1, "GA-GWO": 2, "PSO-SA": 1, "ACO-WOA": 1, "SA": 1}


def run_one(name, env_kwargs, run, budget=None):
    env = Env(**env_kwargs); pop = env.pop; iters = env.iters
    if budget:
        iters = max(1, round(budget / (EVALS_PER_ITER[name] * pop + (1 if name == "PSO-SA" else 0))))
    t0 = time.perf_counter()
    kw = {"steps": budget} if (budget and name == "SA") else {}
    x, fb = ALGORITHMS[name](env, seed_for(name, run), iters, **kw)
    sec = time.perf_counter() - t0
    m = {k: float(v[0]) for k, v in env.metrics(x).items()}
    m.update(Fitness=float(fb), Seconds=sec, Evals=int(env.evals), Iters=iters, Algorithm=name, Run=run)
    return m
