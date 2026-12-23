from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import betainc

from journal.exact import Exact, cost

from ..study import marginal, sample, score, summary

HERE = Path(__file__).parent
SHARES = [0, 4, 8, 20, 50, 80, 92, 96, 100]
D = [100, 98, 95, 92, 90, 80, 70]
M = [10, 25, 50, 100, 250, 500, 1000]
C = [3, 4, 5]
MET = ["AE", "KLD", "coverage", "width"]
RNG = np.random.default_rng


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


def beta(h):
    # Evaluate only terms with nonzero posterior mass.
    c, m = len(h), h.shape[1] - 1
    i, r = np.nonzero(h)
    w = h[i, r]
    lo = np.zeros((2, c))
    hi = lo + 1
    for _ in range(24):
        mid = (lo + hi) / 2
        v = betainc(r + 1, m + c - r - 1, mid[:, i]) * w
        below = np.array([np.bincount(i, row, minlength=c) for row in v]) < np.array([[0.025], [0.975]])
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.vstack([(h @ np.arange(m + 1) + 1) / (m + c), hi])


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
        for label, est in [("FS", summary(h)), ("BCC", beta(h))]:
            result.update(zip([label + t for t in MET], score(y / m, est)))
        rows.append(result)
    return rows


if __name__ == "__main__":
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for m in M:
            for group in pool.map(component, product(C, D, [m], SHARES)):
                rows.extend(group)
            print(m, len(rows), round(perf_counter() - start, 1), sum(r["flag"] for r in rows), flush=True)
    pd.DataFrame(rows).to_csv(HERE / "trials.csv.gz", index=False, float_format="%.12g")
    (HERE / "seconds.txt").write_text(f"{perf_counter() - start:.2f}\n")
