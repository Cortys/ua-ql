import numpy as np
from quapy.method.multiclass import Exact, cost, marginal, sample, sparse_bcc_summary, summary

from .common import MET, RESULTS, RNG, score

HERE = RESULTS / "pooled"
SHARES = [0, 4, 8, 20, 50, 80, 92, 96, 100]
D = [100, 98, 95, 92, 90, 80, 70]
M = [10, 25, 50, 100, 250, 500, 1000]
C = [3, 4, 5]


def population(c, s):
    rng = RNG([4316, c, s])
    f = rng.integers(c)
    p = np.insert((1 - s / 100) * rng.dirichlet(np.ones(c - 1)), f, s / 100)
    return f, p


def channel(c, d, rng):
    return np.array(
        [np.insert(row * (1 - d / 100), i, d / 100) for i, row in enumerate(rng.dirichlet(np.ones(c - 1), c))]
    )


def infer(cal, k, seed):
    m = sum(k)
    if cost(k) <= 100000:
        e = Exact(cal, m)
        return marginal(e.support, e.posterior(k), m), {
            "exact": True,
            "retry": False,
            "flag": False,
            "draws": 0,
            "mc": 0,
            "tv": 0,
            "end_mc": 0,
        }
    diag = {"exact": False}
    for n in [3000, 16000]:
        hs = []
        for j in range(2):
            x, w = sample(cal + 0.5, k, n, RNG([*seed, n, j]))
            hs.append(marginal(x, w, m))
            diag[f"ess{j}"] = 1 / (w @ w)
        diff = abs(summary(hs[0]) - summary(hs[1]))
        mc = diff[0].mean()
        flag = min(diag["ess0"], diag["ess1"]) < 20 or mc > 0.01
        diag.update(
            retry=n > 3000,
            draws=2 * n,
            mc=mc,
            flag=flag,
            end_mc=diff[1:].mean(),
            tv=abs(hs[0] - hs[1]).sum(1).mean() / 2,
        )
        if not flag:
            break
        if n == 16000:
            break
        diag["initial_ess"] = min(diag["ess0"], diag["ess1"])
        diag["initial_mc"] = mc
    return np.mean(hs, axis=0), diag


def component(key):
    c, d, m, s = key
    f, p = population(c, s)
    rows = []
    for rep in range(30):
        seed = [7331, c, d, m, s, rep]
        rng = RNG(seed)
        a = channel(c, d, rng)
        cal = np.array([rng.multinomial(1000, row) for row in a])
        y = rng.multinomial(m, p)
        k = sum(rng.multinomial(int(v), row) for v, row in zip(y, a))
        h, diag = infer(cal, k, seed)
        result = dict(C=c, d=d / 100, m=m, share=s / 100, focal=f, rep=rep, **diag)
        for label, est in [("FS", summary(h)), ("BCC", sparse_bcc_summary(h))]:
            result.update(zip([label + t for t in MET], score(y / m, est)))
        rows.append(result)
    return rows
