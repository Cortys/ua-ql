"""Extend the existing seeded pooled experiment without changing test instances."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln

from journal.importance_study.pooled.report import KEY, aggregate, bootstrap
from journal.importance_study.pooled.run import (
    HERE,
    MET,
    RNG,
    beta,
    channel,
    infer,
    marginal,
    population,
    sample,
    score,
    summary,
)
from journal.importance_study.study import acc

out = Path(__file__).parent


def streamed(a, k, n, rng, partial=False):
    """Same informed sampler, with a common weight scale across chunks."""
    m, c = sum(k), len(k)
    p = a / a.sum(1, keepdims=True)
    b = (c + m * (np.trace(p) / c - 1 / c) ** 2) * (1 + m * acc(p, k / m)) / (m + c)
    r = np.arange(m + 1)
    rise = lambda h: gammaln(h + r) - gammaln(h)
    h = np.zeros((c, m + 1))
    high, total, sq = -np.inf, 0.0, 0.0
    for offset in range(0, n, 64000):
        z = rng.dirichlet(b, min(n - offset, 64000))
        pred = z @ p
        lw = np.log(pred) @ k - np.log(z) @ (b - 1)
        x = np.zeros(z.shape, dtype=int)
        for j, v in enumerate(k):
            t = rng.multinomial(int(v), z * p[:, j] / pred[:, j, None])
            x += t
            for i in range(c):
                lw += (rise(a[i, j]) - r * np.log(p[i, j]))[t[:, i]]
        for i in range(c):
            lw -= rise(a[i].sum())[x[:, i]]
        top = max(high, lw.max())
        scale = np.exp(high - top)
        w = np.exp(lw - top)
        h = h * scale + marginal(x, w, m)
        total, sq, high = total * scale + w.sum(), sq * scale**2 + w @ w, top
    if partial:
        return h, total, sq, high
    return h / total, total**2 / sq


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
    for label, est in [("FS", summary(h)), ("BCC", beta(h))]:
        for t, val in zip(MET, score(y / m, est)):
            row[label + t] = val
    return i, row


if __name__ == "__main__":
    df = pd.read_csv(HERE / "trials.csv.gz")
    assert len(df) == 39690 and df.flag.sum() == 289
    for n in map(int, sys.argv[1:]):
        cache = out / f"retry-{n}.csv"
        ids = df.index[df.flag]
        if not cache.exists():
            with ProcessPoolExecutor(1 if n > 16384000 else 10) as pool:
                for i, row in pool.map(refine, ((i, df.loc[i], n) for i in ids)):
                    df.loc[i] = row
            df.loc[ids].to_csv(cache)
        batch = pd.read_csv(cache, index_col=0)
        assert batch.index.equals(ids)
        df.loc[ids] = batch
        comp, cells = aggregate(df)
        print(n, df.flag.sum(), cells.flag.sum(), flush=True)
        if not df.flag.any():
            assert cells.n.eq(270).all() and len(cells) == 147
            assert (df.loc[~df.exact, ["ess0", "ess1"]] >= 20).all().all() and df.mc.max() <= 0.01
            cells = cells.merge(bootstrap(df), on=KEY, validate="one_to_one")
            for name, data in [("cells", cells), ("components", comp), ("retries", df[df.retry])]:
                data.to_csv(out / (name + ".csv"), index=False)
            print((cells[["AE", "KLD", "gap", "width"]] < 0).sum())
            break
