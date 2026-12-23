"""Small-simplex reference implementation. Rows are true classes."""

from functools import lru_cache
from math import comb, prod

import numpy as np
from scipy.special import betainc, gammaln


def compositions(m, c):
    if c == 1:
        yield (m,)
    else:
        for i in range(m + 1):
            for rest in compositions(m - i, c - 1):
                yield (i, *rest)


def cost(k):
    c = len(k)
    return prod(comb(int(n) + c - 1, c - 1) for n in k)


@lru_cache(maxsize=64)
def grid(m, c):
    a = np.array(list(compositions(m, c)))
    a.flags.writeable = False
    return a


class Exact:
    """One cache per calibration matrix, prior and sample size."""

    def __init__(self, cal, m, prior=0.5):
        a = np.asarray(cal)
        c = len(a)
        if (
            c < 2
            or a.shape != (c, c)
            or not np.issubdtype(a.dtype, np.integer)
            or a.min() < 0
            or m < 1
            or prior <= 0
            or not np.isfinite(prior)
        ):
            raise ValueError("invalid calibration, size or prior")
        self.m, self.c = m, c
        self.support = grid(m, c)
        self.cache = {}
        # Encode first c-1 counts in base m+1. Last is determined.
        self.radix = (m + 1) ** np.arange(c - 1)
        self.codes = self.support[:, :-1] @ self.radix
        alpha = a + prior
        x = np.arange(m + 1)

        def rising(b):
            b = b[..., None]
            return gammaln(b + x) - gammaln(b) - gammaln(x + 1)

        self.cell = rising(alpha)
        self.total = -rising(alpha.sum(axis=1))

    def posterior(self, k):
        k = np.asarray(k)
        if k.shape != (self.c,) or not np.issubdtype(k.dtype, np.integer) or k.min() < 0 or k.sum() != self.m:
            raise ValueError("invalid predicted counts")
        key = tuple(k)
        if key in self.cache:
            return self.cache[key]
        if cost(k) > 2_000_000:
            raise ValueError("allocation budget exceeded")
        # Independent axes enumerate the Cartesian product of column allocations.
        shape = [1] * self.c
        columns = []
        for j, n in enumerate(k):
            dims = shape.copy()
            dims[j] = -1
            columns.append(grid(int(n), self.c).T.reshape(self.c, *dims))
        logw = 0.0
        code = 0
        for i in range(self.c):
            count = sum(col[i] for col in columns)
            if i < self.c - 1:
                code = code + self.radix[i] * count
            logw = logw + self.total[i, count]
            for j, col in enumerate(columns):
                logw += self.cell[i, j, col[i]]
        weights = np.exp(logw.ravel() - logw.max())
        mass = np.bincount(code.ravel(), weights, minlength=(self.m + 1) ** (self.c - 1))[self.codes]
        # Uniform count prior cancels.
        mass /= mass.sum()
        mass.flags.writeable = False
        self.cache[key] = mass
        return mass

    def summary(self, k, bcc=False):
        p = self.posterior(k)
        m, c = self.m, self.c
        marg = np.array([np.bincount(row, p, minlength=m + 1) for row in self.support.T])
        if not bcc:
            limits = np.array([np.searchsorted(row.cumsum(), [0.025, 0.975]) for row in marg])
            return np.array([p @ self.support, *limits.T]) / m
        # q | J ~ Dirichlet(J+1), marginal beta mixture. Invert CDF.
        a = np.arange(m + 1) + 1
        lo = np.zeros((2, c))
        hi = np.ones_like(lo)
        for _ in range(40):
            mid = (lo + hi) / 2
            cdf = (betainc(a, m + c - a, mid[..., None]) * marg).sum(axis=-1)
            below = cdf < np.array([[0.025], [0.975]])
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return np.array([(p @ self.support + 1) / (m + c), *hi])
