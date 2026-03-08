from __future__ import annotations

from uaql.evaluation import ae, bias, se


def test_metrics_values():
    assert ae(0.2, 0.5) == 0.3
    assert se(0.2, 0.5) == 0.09
    assert bias(0.2, 0.5) == 0.3
