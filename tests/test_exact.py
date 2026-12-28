from itertools import product
from math import comb

import numpy as np
import pytest
from quapy.method.confidence import _log_beta_binomial_convolution_pmf
from quapy.method.multiclass import Exact, cost, grid
from scipy.special import softmax
from scipy.stats import beta

from uaql.multiclass.uci import acc, cast


@pytest.mark.parametrize("c", [2, 3, 4])
def test_ordered_polya_urn(c):
    # Independent reference: predict each individual sequentially for fixed J.
    m = 4
    cal = np.arange(c * c).reshape(c, c) % 5
    model = Exact(cal, m)
    G = grid(m, c)
    likelihood = np.zeros((len(G), len(G)))
    index = {tuple(k): i for i, k in enumerate(G)}
    for t, j in enumerate(G):
        labels = np.repeat(np.arange(c), j)
        for predictions in product(range(c), repeat=m):
            a = cal + 0.5
            w = 1.0
            for i, h in zip(labels, predictions):
                w *= a[i, h] / sum(a[i])
                a[i, h] += 1
            likelihood[t, index[tuple(np.bincount(predictions, minlength=c))]] += w
    np.testing.assert_allclose(likelihood.sum(1), 1)
    assert sum(map(cost, G)) == comb(m + c * c - 1, m)
    for k, row in zip(G, likelihood.T):
        p = model.posterior(k)
        assert p is model.posterior(k.copy())
        np.testing.assert_allclose(p, row / row.sum(), rtol=1e-12)


def test_workshop():
    model = Exact([[12, 3], [2, 8]], 25)
    for k in range(26):
        ref = [_log_beta_binomial_convolution_pmf(k, j, 25, 8.5, 2.5, 3.5, 12.5) for j in range(26)]
        np.testing.assert_allclose(model.posterior([25 - k, k])[::-1], softmax(ref), rtol=1e-11)


def test_bcc_unit_sample():
    cal = np.array([[8, 1, 1], [0, 3, 1], [1, 1, 4]])
    b = Exact(cal, 1, 1)
    p, low, h = b.summary([0, 1, 0], True)
    w = (cal[:, 1] + 1) / (cal.sum(1) + 3)
    w /= w.sum()
    np.testing.assert_allclose(p, (1 + w) / 4)
    for x, u in [(low, 0.025), (h, 0.975)]:
        np.testing.assert_allclose(w * beta.cdf(x, 2, 2) + (1 - w) * beta.cdf(x, 1, 3), u, atol=1e-10)


def test_bounds():
    A = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    np.testing.assert_allclose(acc(A, [0.5, 0.5, 0]), [0.5, 0.5, 0])
    for k in grid(25, 3):
        p = cast(acc(A, k / 25), 25)
        assert min(p) >= 0 and np.isclose(sum(p), 1)
        np.testing.assert_allclose(p * 25, np.round(p * 25))
    model = Exact(np.eye(4, dtype=int), 25)
    for bad in ([7, 6, 6, 6], [-1, 1, 0, 25], [1, 2, 3, 4]):
        with pytest.raises(ValueError):
            model.posterior(bad)


@pytest.mark.parametrize("k", [[2, 1, 1], [1, 0, 2, 1], [0, 1, 0, 1, 2]])
@pytest.mark.parametrize("prior", [0.5, 1.0])
def test_convolution_matches_enumeration(k, prior):
    from quapy.method.multiclass.quadrature import exact_rows

    c = len(k)
    cal = np.arange(c * c).reshape(c, c) % 5 + 2
    marginals = exact_rows(cal + prior, np.array(k))
    counts = grid(sum(k), c)
    weights = Exact(cal, sum(k), prior).posterior(np.array(k))
    for i, row in enumerate(marginals):
        expected = np.bincount(counts[:, i], weights=weights, minlength=sum(k) + 1)
        np.testing.assert_allclose(row, expected, atol=1e-12)
