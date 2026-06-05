from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from quapy.method.confidence import DiscretePushdownACC, FiniteSamplePushdownACC
from sklearn.datasets import make_classification

from uaql.methods import make_quantifier, round_quant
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
            "discrete_pushdown_acc": {
                "inherit_from": "pushdown_acc",
                "posterior_support": "discrete",
            },
            "finite_sample_pushdown_acc": {
                "inherit_from": "pushdown_acc",
                "posterior_support": "finite_sample",
                "summary": "rounded_mean",
            },
            "mean_finite_sample_pushdown_acc": {
                "inherit_from": "pushdown_acc",
                "posterior_support": "finite_sample",
                "summary": "mean",
            },
            "mode_finite_sample_pushdown_acc": {
                "inherit_from": "pushdown_acc",
                "posterior_support": "finite_sample",
                "summary": "mode",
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


def test_round_quant_uses_largest_remainder_grid_rounding():
    quant = np.array([
        [0.26, 0.34, 0.40],
        [0.333, 0.333, 0.334],
    ])

    rounded = round_quant(quant, tuple_size=10)

    assert np.allclose(
        rounded,
        np.array([
            [0.3, 0.3, 0.4],
            [0.3, 0.3, 0.4],
        ]),
    )
    assert np.allclose(rounded.sum(axis=-1), 1.0)
    assert np.allclose(rounded * 10, np.rint(rounded * 10))


def test_round_quant_supports_single_prevalence_vector():
    rounded = round_quant(np.array([0.21, 0.79]), tuple_size=7)

    assert rounded.shape == (2,)
    assert np.allclose(rounded, np.array([1 / 7, 6 / 7]))
    assert np.allclose(rounded.sum(), 1.0)


@pytest.mark.parametrize("method_name", ["discrete_acc", "discrete_pacc"])
def test_discrete_acc_pacc_predictions_are_on_sample_grid(method_name: str):
    X, y = make_classification(
        n_samples=220,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=11,
    )
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    val_split = (X[:60], y[:60])

    cfg = {
        "model": {"params": {"solver": "liblinear", "max_iter": 300, "C": 1.0}},
        "methods": {
            "acc": {"val_split": val_split, "norm": "clip"},
            "pacc": {"val_split": val_split, "norm": "clip"},
            "discrete_acc": {"inherit_from": "acc", "method": "acc", "discretize": True},
            "discrete_pacc": {"inherit_from": "pacc", "method": "pacc", "discretize": True},
        },
    }
    sample_size = 23

    clf = make_classifier(cfg, random_state=0)
    q = make_quantifier(method_name, classifier=clf, config=cfg)
    q.fit(X[60:], y[60:])
    prev = q.quantify(X[60 : 60 + sample_size])

    assert prev.shape == (2,)
    assert np.isfinite(prev).all()
    assert np.all(prev >= 0)
    assert np.all(prev <= 1)
    assert abs(prev.sum() - 1.0) < 1e-8
    assert np.allclose(prev * sample_size, np.rint(prev * sample_size))


def test_discrete_pushdown_acc_uses_conditional_grid_posterior_with_confidence():
    X, y = make_classification(
        n_samples=220,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=17,
    )
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])

    cfg = _config_with_method("discrete_pushdown_acc")
    cfg["methods"]["discrete_pushdown_acc"]["val_split"] = (X[:60], y[:60])
    clf = make_classifier(cfg, random_state=0)
    q = make_quantifier("discrete_pushdown_acc", classifier=clf, config=cfg)

    assert isinstance(q, DiscretePushdownACC)

    q.fit(X[60:], y[60:])
    sample_size = 23
    X_sample = X[60 : 60 + sample_size]
    prev, region = q.quantify_conf(X_sample, confidence_level=0.9)

    grid, posterior_mass = q._discrete_prevalence_posterior(q.classify(X_sample))

    assert grid.shape == (sample_size + 1,)
    assert posterior_mass.shape == (sample_size + 1,)
    assert np.isfinite(posterior_mass).all()
    assert np.all(posterior_mass >= 0)
    assert abs(posterior_mass.sum() - 1.0) < 1e-8
    assert prev.shape == (2,)
    assert np.isfinite(prev).all()
    assert abs(prev.sum() - 1.0) < 1e-8
    assert np.allclose(prev * sample_size, np.rint(prev * sample_size))
    assert np.all(region.I_low <= region.I_high)


def test_finite_sample_pushdown_acc_factory_uses_beta_binomial_posterior():
    X, y = make_classification(
        n_samples=220,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=19,
    )
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])

    cfg = _config_with_method("finite_sample_pushdown_acc")
    cfg["methods"]["finite_sample_pushdown_acc"]["val_split"] = (X[:60], y[:60])
    clf = make_classifier(cfg, random_state=0)
    q = make_quantifier("finite_sample_pushdown_acc", classifier=clf, config=cfg)

    assert isinstance(q, FiniteSamplePushdownACC)
    assert q.summary == "rounded_mean"

    q.fit(X[60:], y[60:])
    sample_size = 23
    X_sample = X[60 : 60 + sample_size]
    prev, region = q.quantify_conf(X_sample, confidence_level=0.9)
    grid, posterior_mass = q._discrete_prevalence_posterior(q.classify(X_sample))

    assert grid.shape == (sample_size + 1,)
    assert posterior_mass.shape == (sample_size + 1,)
    assert abs(posterior_mass.sum() - 1.0) < 1e-8
    assert prev.shape == (2,)
    assert np.isfinite(prev).all()
    assert abs(prev.sum() - 1.0) < 1e-8
    assert np.allclose(prev * sample_size, np.rint(prev * sample_size))
    assert np.all(region.I_low <= region.I_high)


def test_mean_finite_sample_pushdown_acc_factory_uses_unrounded_posterior_mean():
    X, y = make_classification(
        n_samples=220,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=29,
    )
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])

    cfg = _config_with_method("mean_finite_sample_pushdown_acc")
    cfg["methods"]["mean_finite_sample_pushdown_acc"]["val_split"] = (X[:60], y[:60])
    clf = make_classifier(cfg, random_state=0)
    q = make_quantifier("mean_finite_sample_pushdown_acc", classifier=clf, config=cfg)

    assert isinstance(q, FiniteSamplePushdownACC)
    assert q.summary == "mean"

    q.fit(X[60:], y[60:])
    X_sample = X[60:83]
    prev, region = q.quantify_conf(X_sample, confidence_level=0.9)
    grid, posterior_mass = q._discrete_prevalence_posterior(q.classify(X_sample))

    assert prev.shape == (2,)
    assert np.isfinite(prev).all()
    assert abs(prev.sum() - 1.0) < 1e-8
    assert np.isclose(prev[1], np.sum(grid * posterior_mass))
    assert np.all(region.I_low <= region.I_high)


@pytest.mark.parametrize(
    "method_name",
    [
        "pushdown_acc",
        "pushdown_pacc",
        "mean_finite_sample_pushdown_acc",
        "mode_finite_sample_pushdown_acc",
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
