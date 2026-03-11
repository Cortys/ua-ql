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
            method_name: {
                "val_split": None,
                "num_posterior_samples": 2000,
                "posterior_seed": 0,
                "n_grid_tpr": 60,
                "n_grid_fpr": 60,
                "q_grid_size": 201,
                "q_prior": "uniform",
                "q_prior_alpha": 1.0,
                "q_prior_beta": 1.0,
                "log_space": True,
                "posterior_conditional_samples": 1024,
                "sampling_backend": "auto",
            }
        },
    }


@pytest.mark.parametrize(
    "method_name",
    [
        "pushdown_acc",
        "pushdown_pacc",
        "pushdown_acc_discrete",
        "pushdown_pacc_discrete",
        "bayesian_cc_discrete",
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
    q.fit(X[60:], y[60:])
    prev = q.quantify(X[:20])
    assert prev.shape == (2,)
    assert np.isfinite(prev).all()
    assert np.all(prev >= 0)
    assert np.all(prev <= 1)
    assert abs(prev.sum() - 1.0) < 1e-8
