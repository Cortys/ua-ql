from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from uaql.methods import make_quantifier
from uaql.preprocessing import make_classifier


def _config_with_method(method_name: str):
    return {
        "model": {"params": {"solver": "liblinear", "max_iter": 300, "C": 1.0}},
        "methods": {
            "pushdown_acc": {
                "method": "pushdown_acc",
                "val_split": None,
                "num_posterior_samples": 2000,
                "posterior_seed": 0,
                "q_grid_size": 201,
                "sampling_backend": "auto",
                "support_strategy": "clip",
                "transfer_epsilon": 0.0,
                "transfer_distance": "fisher",
            },
            "pushdown_acc_reject_small_denominator": {
                "inherit_from": "pushdown_acc",
                "support_strategy": "reject_small_denominator",
            },
            "pushdown_acc_fisher_050_reject_small_denominator": {
                "inherit_from": "pushdown_acc_reject_small_denominator",
                "transfer_epsilon": 0.5,
                "transfer_distance": "fisher",
            },
            "pushdown_acc_fisher_100_reject_small_denominator": {
                "inherit_from": "pushdown_acc_reject_small_denominator",
                "transfer_epsilon": 1.0,
                "transfer_distance": "fisher",
            },
            "pushdown_pacc": {
                "method": "pushdown_pacc",
                "val_split": None,
                "num_posterior_samples": 2000,
                "posterior_seed": 0,
                "q_grid_size": 201,
                "sampling_backend": "auto",
                "support_strategy": "clip",
                "transfer_epsilon": 0.0,
                "transfer_distance": "fisher",
            },
            "pushdown_pacc_reject_small_denominator": {
                "inherit_from": "pushdown_pacc",
                "support_strategy": "reject_small_denominator",
            },
            "pushdown_pacc_fisher_050_reject_small_denominator": {
                "inherit_from": "pushdown_pacc_reject_small_denominator",
                "transfer_epsilon": 0.5,
                "transfer_distance": "fisher",
            },
            "pushdown_pacc_fisher_100_reject_small_denominator": {
                "inherit_from": "pushdown_pacc_reject_small_denominator",
                "transfer_epsilon": 1.0,
                "transfer_distance": "fisher",
            },
        },
    }


@pytest.mark.parametrize(
    "method_name",
    [
        "pushdown_acc",
        "pushdown_pacc",
        "pushdown_acc_fisher_050_reject_small_denominator",
        "pushdown_acc_fisher_100_reject_small_denominator",
        "pushdown_pacc_fisher_050_reject_small_denominator",
        "pushdown_pacc_fisher_100_reject_small_denominator",
    ],
)
def test_make_quantifier_methods(method_name: str):
    X, y = make_classification(
        n_samples=200,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=5,
    )
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])

    cfg = _config_with_method(method_name)
    cfg["methods"][method_name]["val_split"] = (X[:60], y[:60])
    clf = make_classifier(cfg, random_state=0)
    q = make_quantifier(method_name, classifier=clf, config=cfg)
    if "fisher_050" in method_name:
        assert q.transfer_epsilon == 0.5
        assert q.transfer_distance == "fisher"
        assert q.support_strategy == "reject_small_denominator"
    if "fisher_100" in method_name:
        assert q.transfer_epsilon == 1.0
        assert q.transfer_distance == "fisher"
        assert q.support_strategy == "reject_small_denominator"
    q.fit(X[60:], y[60:])
    prev = q.quantify(X[:20])
    assert prev.shape == (2,)
    assert np.isfinite(prev).all()
    assert np.all(prev >= 0)
    assert np.all(prev <= 1)
    assert abs(prev.sum() - 1.0) < 1e-8


def test_bayesian_cc_binary_grid_backend_with_cache():
    X, y = make_classification(
        n_samples=220,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=7,
    )
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])

    cfg = {
        "model": {"params": {"solver": "liblinear", "max_iter": 300, "C": 1.0}},
        "methods": {
            "bayesian_cc": {
                "val_split": (X[:70], y[:70]),
                "backend": "binary_grid",
                "cache_posteriors": True,
                "num_samples": 101,
                "q_grid_size": 101,
                "posterior_conditional_samples": 128,
                "posterior_seed": 0,
            }
        },
    }
    clf = make_classifier(cfg, random_state=0)
    q = make_quantifier("bayesian_cc", classifier=clf, config=cfg)

    q.fit(X[70:], y[70:])
    prev, region = q.quantify_conf(X[:30], confidence_level=0.9)
    prev_again, region_again = q.quantify_conf(X[:30], confidence_level=0.9)

    assert q.backend == "binary_grid"
    assert q.cache_posteriors is True
    assert len(q._posterior_cache) == 1
    assert prev.shape == (2,)
    assert np.isfinite(prev).all()
    assert np.all(prev >= 0)
    assert np.all(prev <= 1)
    assert abs(prev.sum() - 1.0) < 1e-8
    assert np.allclose(prev, prev_again)
    assert np.allclose(region.I_low, region_again.I_low)
    assert np.all(region.I_low <= region.I_high)
