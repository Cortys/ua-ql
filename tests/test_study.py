import unittest
from unittest.mock import Mock

import numpy as np
from quapy.method.multiclass import Exact, acc, marginal, sample, summary

from uaql.multiclass.common import RNG, channel


class TestStudy(unittest.TestCase):
    def test_acc_rank_deficient(self):
        p = np.array([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
        for f, expected in [
            ([0.31, 0.59, 0.10], [0.31, 0.59, 0.10]),
            ([0, 1, 0], [0.1, 0.8, 0.1]),
        ]:
            fit = acc(p, np.array(f))
            self.assertTrue((fit >= 0).all())
            self.assertAlmostEqual(fit.sum(), 1)
            np.testing.assert_allclose(fit @ p, expected, atol=1e-6)

    def test_acc_center(self):
        p = channel(3, 0.8)
        k = np.array([45, 31, 24])
        rng = Mock(wraps=RNG(42))
        sample(p * 1000, k, 32, rng)
        b, _ = rng.dirichlet.call_args.args
        expected = (1 + 100 * np.array([0.5, 0.3, 0.2])) / 103
        np.testing.assert_allclose(b / b.sum(), expected, atol=1e-6)

    def test_informed_concentration(self):
        # With one occupied column and identical rows, q stays uniform.
        # A near-diagonal channel instead puts the absent classes below the old floor.
        k = np.array([25, 0, 0])
        for p in (np.ones((3, 3)) / 3, channel(3, 0.99)):
            rng = Mock(wraps=RNG(42))
            sample(p * 1000, k, 32, rng)
            b, n = rng.dirichlet.call_args.args
            self.assertEqual(n, 32)
            self.assertAlmostEqual(b.sum(), 3 + 25 * (p[0, 0] - 1 / 3) ** 2)
            if p[0, 0] > 0.9:
                self.assertLess(b[1], 0.8)
            else:
                np.testing.assert_allclose(b, 1)

    def test_exact(self):
        for k in [np.array([3, 2, 1]), np.array([4, 1, 1, 0])]:
            cal = (channel(len(k), 0.7) * 120).round().astype(int)
            e = Exact(cal, sum(k))
            h = marginal(e.support, e.posterior(k), sum(k))
            for bcc in [True, False]:
                np.testing.assert_allclose(summary(h, bcc), e.summary(k, bcc), atol=1e-7)
            for method in ["uniform", "informed"]:
                x, w = sample(cal + 0.5, k, 60000, RNG(33), method)
                self.assertTrue((x.sum(1) == sum(k)).all())
                self.assertAlmostEqual(w.sum(), 1)
                self.assertLess(abs(h - marginal(x, w, sum(k))).sum(1).mean() / 2, 0.03)
