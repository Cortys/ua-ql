"""Verify the streamed sampler against the original and a single global normalization."""

import numpy as np
from quapy.method.multiclass import marginal, sample, streamed

from uaql.multiclass.common import RNG
from uaql.multiclass.pooled import channel

for c in [3, 4, 5]:
    rng = RNG(c)
    a = np.array([rng.multinomial(1000, r) for r in channel(c, 70, rng)]) + 0.5
    k = rng.multinomial(1000, a[0] / a[0].sum())
    x, w = sample(a, k, 64000, RNG(317))
    h, ess = streamed(a, k, 64000, RNG(317))
    np.testing.assert_allclose(h, marginal(x, w, 1000), atol=1e-11)
    np.testing.assert_allclose(ess, 1 / (w @ w), rtol=1e-10)
    gen = RNG(318)
    parts = [streamed(a, k, n, gen, True) for n in (64000, 12000)]
    weights = np.exp([t[3] - max(p[3] for p in parts) for t in parts])
    total = sum(t[1] * v for t, v in zip(parts, weights))
    h, ess = streamed(a, k, 76000, RNG(318))
    np.testing.assert_allclose(h, sum(t[0] * v for t, v in zip(parts, weights)) / total, atol=1e-12)
    np.testing.assert_allclose(ess, total**2 / sum(t[2] * v * v for t, v in zip(parts, weights)))
    print(c, "passed")
