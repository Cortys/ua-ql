"""Check quadrature moments and large-m marginals against direct convolution."""

import numpy as np
from scipy.special import betaln
from scipy.stats import betabinom

from journal.importance_study.study import RNG, channel
from journal.multiclass.extension.quadrature import exact_rows, rule

for c in [3, 4, 5, 6, 8, 10]:
    for m in [25, 50, 100]:
        r = np.arange(m + 1)
        total = 1000 + c / 2
        x, w = rule(total, m // 2 + 1)
        computed = w @ (x[:, None] ** r)
        expected = np.exp(betaln(1 + r, total - 1) - betaln(1, total - 1))
        np.testing.assert_allclose(computed, expected, rtol=1e-9, atol=0)
        for rep, d in enumerate([0.7, 0.9, 0.98]):
            rng = RNG([111, c, rep])
            a = np.array([rng.multinomial(1000, row) for row in channel(c, d)]) + 0.5
            k = np.zeros(c, dtype=int)
            k[0] = m
            h = exact_rows(a, k)
            # With one active predicted class the row weights are beta-binomial.
            rows = [betabinom.pmf(r, r, v, total - v) for v in a[:, 0]]
            for i, row in enumerate(rows):
                other = np.ones(1)
                for j, q in enumerate(rows):
                    if j != i:
                        other = np.convolve(other, q)[: m + 1]
                mass = row * other[::-1]
                np.testing.assert_allclose(h[i], mass / mass.sum(), rtol=1e-9, atol=1e-12)
print("All 18 moment checks and 54 independent marginal checks passed.")
