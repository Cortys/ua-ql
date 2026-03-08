from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AppSample:
    sample_id: str
    target_prevalence: float
    realized_prevalence: float
    X_sample: pd.DataFrame
    y_sample: np.ndarray
    status: str


def generate_app_samples(
    X_pool,
    y_pool,
    sample_size: int,
    prevalences: list[float],
    repeats_per_prevalence: int,
    random_state: int,
    allow_replacement: bool = False,
):
    X_pool = X_pool.reset_index(drop=True) if isinstance(X_pool, pd.DataFrame) else pd.DataFrame(X_pool)
    y_pool = np.asarray(y_pool, dtype=int)

    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y_pool == 1)
    neg_idx = np.flatnonzero(y_pool == 0)

    samples: list[AppSample] = []
    for p in prevalences:
        p = float(p)
        for repeat in range(int(repeats_per_prevalence)):
            n_pos = int(round(p * sample_size))
            n_neg = int(sample_size - n_pos)

            needs_replacement = allow_replacement or n_pos > len(pos_idx) or n_neg > len(neg_idx)
            status = "ok" if not needs_replacement else "replacement_fallback"

            pos_sel = rng.choice(pos_idx, size=n_pos, replace=needs_replacement)
            neg_sel = rng.choice(neg_idx, size=n_neg, replace=needs_replacement)
            idx = np.concatenate([pos_sel, neg_sel])
            rng.shuffle(idx)

            X_sample = X_pool.iloc[idx].reset_index(drop=True)
            y_sample = y_pool[idx]
            realized = float(y_sample.mean()) if len(y_sample) else float("nan")

            samples.append(
                AppSample(
                    sample_id=f"p{p:.4f}_r{repeat:03d}",
                    target_prevalence=p,
                    realized_prevalence=realized,
                    X_sample=X_sample,
                    y_sample=y_sample,
                    status=status,
                )
            )

    return samples
