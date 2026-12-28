from time import process_time

import numpy as np
import pandas as pd
from quapy.method.multiclass import exact_rows, marginal, sample, summary

from .common import RESULTS, RNG, channel

root = RESULTS / "validation"
cache = root / "cache"
methods = ["uniform", "informed"]


def compute(job):
    c, m, i, k, do_exact = job
    path = cache / f"{c}-{m}-{i}-{int(do_exact)}.csv"
    if path.exists():
        return pd.read_csv(path)
    rep = i % 3
    rng = RNG([111, c, rep])
    d = [0.7, 0.9, 0.98][rep]
    a = np.array([rng.multinomial(1000, r) for r in channel(c, d)]) + 0.5
    ref = None
    sec = np.nan
    if do_exact:
        start = process_time()
        h = exact_rows(a, k)
        ref = summary(h)[0]
        sec = process_time() - start
        np.testing.assert_allclose(ref.sum(), 1, atol=1e-10)
    records = []
    for seed in range(5):
        for method in methods:
            start = process_time()
            x, w = sample(a, k, 12000, RNG([112, c, m, i, seed]), method)
            mu = summary(marginal(x, w, m))[0]
            elapsed = process_time() - start
            err = abs(mu - ref).mean() if do_exact else np.nan
            records.append(
                {
                    "C": c,
                    "m": m,
                    "case": i,
                    "K": "-".join(map(str, k)),
                    "d": d,
                    "seed": seed,
                    "method": method,
                    "states": int(np.prod(k + 1)),
                    "conv_ms": sec * 1000,
                    "sample_ms": elapsed * 1000,
                    "MAE": err,
                    "ESS": 1 / (w @ w),
                }
            )
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)
    return df


def validation_jobs():
    jobs = []
    for c in [3, 4, 5, 6, 8, 10]:
        for m in [25, 50, 100]:
            gen = RNG([20261223, c, m])
            ks = [
                np.diff(np.r_[-1, np.sort(gen.choice(m + c - 1, c - 1, replace=False)), m + c - 1]) - 1
                for _ in range(30)
            ]
            ok = max(np.prod(k + 1) for k in ks) <= 25_000_000
            if not ok:
                continue
            jobs.extend((c, m, i, k, ok) for i, k in enumerate(ks))
    jobs.sort(key=lambda t: -np.prod(t[3] + 1) if t[-1] else 0)
    return jobs
