"""Extend the seeded pooled experiment without changing test instances."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from quapy.method.multiclass import marginal, sample, sparse_bcc_summary, streamed, summary

from .common import MET, RNG, score
from .pooled import channel, infer, population


def part(args):
    a, k, n, seed = args
    return streamed(a, k, n, RNG(seed), True)


def parallel(a, k, n, seed):
    with ProcessPoolExecutor(12) as pool:
        parts = list(pool.map(part, [(a, k, n // 16, [*seed, t]) for t in range(16)]))
    high = max(t[-1] for t in parts)
    weights = np.exp([t[-1] - high for t in parts])
    total = sum(w * t[1] for w, t in zip(weights, parts))
    return (
        sum(w * t[0] for w, t in zip(weights, parts)) / total,
        total**2 / sum(w * w * t[2] for w, t in zip(weights, parts)),
    )


def refine(job):
    i, row, n = job
    c, d, m, s = int(row.C), round(100 * row.d), int(row.m), round(100 * row.share)
    seed = [7331, c, d, m, s, int(row.rep)]
    rng = RNG(seed)
    a = channel(c, d, rng)
    cal = np.array([rng.multinomial(1000, r) for r in a])
    y = rng.multinomial(m, population(c, s)[1])
    k = sum(rng.multinomial(int(v), r) for v, r in zip(y, a))
    if n == 64000:
        old, diag = infer(cal, k, seed)
        assert diag["flag"]
        np.testing.assert_allclose(score(y / m, summary(old)), [row["FS" + t] for t in MET], atol=1e-10)
    hs = []
    for j in range(2):
        if n > 256000:
            if n > 16384000:
                h, ess = parallel(cal + 0.5, k, n, [*seed, n, j])
            else:
                h, ess = streamed(cal + 0.5, k, n, RNG([*seed, n, j]))
            hs.append(h)
            row[f"ess{j}"] = ess
            continue
        x, w = sample(cal + 0.5, k, n, RNG([*seed, n, j]))
        hs.append(marginal(x, w, m))
        row[f"ess{j}"] = 1 / (w @ w)
    diff = abs(summary(hs[0]) - summary(hs[1]))
    row["mc"], row["end_mc"] = diff[0].mean(), diff[1:].mean()
    row["tv"] = abs(hs[0] - hs[1]).sum(1).mean() / 2
    row["draws"] = 2 * n
    row["flag"] = min(row.ess0, row.ess1) < 20 or row.mc > 0.01
    h = np.mean(hs, axis=0)
    for label, est in [("FS", summary(h)), ("BCC", sparse_bcc_summary(h))]:
        for t, val in zip(MET, score(y / m, est)):
            row[label + t] = val
    return i, row
