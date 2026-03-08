from __future__ import annotations

import numpy as np
import pandas as pd

from uaql.protocol import generate_app_samples


def test_generate_app_samples_deterministic_ids_and_size():
    X = pd.DataFrame({"x": np.arange(200)})
    y = np.asarray(([0] * 120) + ([1] * 80))

    samples = generate_app_samples(
        X_pool=X,
        y_pool=y,
        sample_size=40,
        prevalences=[0.0, 0.5, 1.0],
        repeats_per_prevalence=2,
        random_state=42,
        allow_replacement=False,
    )

    assert len(samples) == 6
    assert all(len(s.y_sample) == 40 for s in samples)
    assert [s.sample_id for s in samples][:2] == ["p0.0000_r000", "p0.0000_r001"]


def test_generate_app_samples_reproducible():
    X = pd.DataFrame({"x": np.arange(100)})
    y = np.asarray(([0] * 50) + ([1] * 50))

    a = generate_app_samples(X, y, 30, [0.3, 0.7], 2, random_state=9)
    b = generate_app_samples(X, y, 30, [0.3, 0.7], 2, random_state=9)

    for sa, sb in zip(a, b):
        assert sa.X_sample.equals(sb.X_sample)
        assert (sa.y_sample == sb.y_sample).all()
