from pathlib import Path

import numpy as np

RESULTS = Path("results/journal")
MET = ["AE", "KLD", "coverage", "width"]
RNG = np.random.default_rng


def channel(c, d):
    a = np.full((c, c), (1 - d) / (c - 1))
    np.fill_diagonal(a, d)
    return a


def score(y, s):
    p, low, high = s

    def smooth(x):
        z = x.clip(1e-12)
        return z / z.sum()

    a = smooth(y)
    return [abs(p - y).mean(), a @ np.log(a / smooth(p)), ((low <= y) & (y <= high)).mean(), (high - low).mean()]
