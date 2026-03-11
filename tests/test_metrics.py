from __future__ import annotations

import math

from uaql.evaluation import ae, bias, coverage_at_p, kld, metric_row, rae, se


def test_metrics_values():
    assert ae(0.2, 0.5) == 0.3
    assert se(0.2, 0.5) == 0.09
    assert bias(0.2, 0.5) == 0.3
    assert math.isclose(rae(0.2, 0.5), 1.5)
    assert math.isclose(kld(0.2, 0.5), 0.19274475702175753)


def test_uncertainty_metrics_in_metric_row():
    metrics = metric_row(0.4, 0.45, ci_low=0.3, ci_high=0.55)
    assert math.isclose(metrics["CI_SIZE"], 0.25)
    assert metrics["COVERED"] == 1.0
    assert coverage_at_p(0.6, 0.3, 0.55) == 0.0
