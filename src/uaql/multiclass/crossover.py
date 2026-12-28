from itertools import product
from math import comb

import numpy as np
from quapy.method.multiclass import Exact, cost, sample

from .common import RESULTS, RNG, score

HERE = RESULTS / "crossover"
CS = [2, 3, 4, 5, 10, 20]
MS = [10, 25, 50, 100, 250, 500, 1000]
SHARES = [0, 0.04, 0.08, 0.20, 0.50, 0.80, 0.92, 0.96, 1]
DS = [70, 90, 98]


def scenario(c, d, s, r, m):
    seed = [5612, c, d, s, r]
    rng = RNG(seed)
    f = rng.integers(c)
    p = np.insert(rng.dirichlet(np.ones(c - 1)) * (1 - SHARES[s]), f, SHARES[s])
    A = np.array([np.insert(rng.dirichlet(np.ones(c - 1)) * (1 - d / 100), i, d / 100) for i in range(c)])
    cal = np.array([rng.multinomial(1000, row) for row in A])
    rng = RNG(seed + [m])
    y = rng.multinomial(m, p)
    k = sum(rng.multinomial(int(v), row) for v, row in zip(y, A))
    return cal, y, k, seed + [m]


def losses(x, y):
    c, m = len(y), y.sum()
    fs = x / m
    bcc = (x + 1) / (m + c)
    metrics = []
    for p in [fs, bcc]:
        ae, kl = score(y / m, [p] * 3)[:2]
        metrics.extend([ae * c / 2, kl])
    return np.array(metrics)


def pair(cal, k, seed, n):
    xs, ess = [], []
    for i in range(2):
        x, w = sample(cal + 0.5, k, n, RNG(seed + [n, i]))
        xs.append(w @ x)
        ess.append(1 / (w @ w))
    return np.array(xs), min(ess)


def one(job):
    c, m, d, s, r, n = job
    cal, y, k, seed = scenario(c, d, s, r, m)
    row = {"C": c, "m": m, "d": d, "s": s, "r": r}
    if cost(k) <= 300000 and comb(m + c - 1, c - 1) <= 50000 and (m + 1) ** (c - 1) <= 500000:
        e = Exact(cal, m)
        x = e.posterior(k) @ e.support
        xs = np.array([x, x])
        row.update(n=0, ess=np.nan)
    else:
        xs, ess = pair(cal, k, seed, n)
        if n != 1024 and (ess < 60 or abs(xs[0] - xs[1]).sum() / (2 * m) > 0.025):
            n = 8192
            xs, ess = pair(cal, k, seed, n)
        row.update(n=n, ess=ess)
    a, b = [losses(x, y) for x in xs]
    metrics = losses(xs.mean(0), y)
    row.update(zip(["fs", "kf", "bcc", "kb"], metrics))
    row.update(mc=abs(xs[0] - xs[1]).sum() / (2 * m), g1=a[2] - a[0], g2=b[2] - b[0], b1=a[2], b2=b[2])
    if n != 1024 and r == 1 and s in [0, 2, 4]:
        budget = 4096 if not row["n"] else 16384
        ref, re = pair(cal, k, seed + [777], budget)
        u = losses(ref.mean(0), y)
        row.update(
            checkTV=abs(ref.mean(0) - xs.mean(0)).sum() / (2 * m),
            checkGap=u[2] - u[0] - metrics[2] + metrics[0],
            checkESS=re,
        )
    return row


EXTRA = {2: [150, 350, 750], 3: [175, 350, 750], 4: [175, 350, 750], 5: [350, 750], 10: [750], 20: []}


def batches(extra):
    repetitions = range(11, 21) if extra else range(1, 11)
    for c in CS[:4] if extra else CS:
        for m in sorted(MS + EXTRA[c]):
            yield c, m, product([c], [m], DS, range(len(SHARES)), repetitions, [2048])
