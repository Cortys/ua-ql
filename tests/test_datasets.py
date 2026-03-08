from __future__ import annotations

from uaql.datasets import load_dataset


def _config():
    return {
        "datasets": {
            "datasets": {
                "toy": {
                    "source": "synthetic",
                    "n_samples": 400,
                    "n_features": 8,
                    "n_informative": 4,
                    "n_redundant": 1,
                    "random_state": 7,
                }
            }
        },
        "splits": {"train_size": 0.5, "val_size": 0.25, "test_size": 0.25},
    }


def test_load_dataset_binary_and_split_sizes():
    bundle = load_dataset("toy", split_seed=11, config=_config())

    assert set(bundle.y_train.tolist() + bundle.y_val.tolist() + bundle.y_test_pool.tolist()) <= {0, 1}
    assert len(bundle.y_train) == 200
    assert len(bundle.y_val) == 100
    assert len(bundle.y_test_pool) == 100


def test_load_dataset_reproducible_with_same_seed():
    bundle_a = load_dataset("toy", split_seed=3, config=_config())
    bundle_b = load_dataset("toy", split_seed=3, config=_config())

    assert bundle_a.X_train.equals(bundle_b.X_train)
    assert (bundle_a.y_train == bundle_b.y_train).all()
