from __future__ import annotations

import math


def ae(true_q: float, pred_q: float) -> float:
    return float(abs(pred_q - true_q))


def se(true_q: float, pred_q: float) -> float:
    return float((pred_q - true_q) ** 2)


def bias(true_q: float, pred_q: float) -> float:
    return float(pred_q - true_q)


def rae(true_q: float, pred_q: float, epsilon: float = 1e-12) -> float:
    denom = max(abs(true_q), epsilon)
    return float(abs(pred_q - true_q) / denom)


def kld(true_q: float, pred_q: float, epsilon: float = 1e-12) -> float:
    p = min(max(true_q, epsilon), 1.0 - epsilon)
    q = min(max(pred_q, epsilon), 1.0 - epsilon)
    return float(p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q)))


def ci_size(ci_low: float, ci_high: float) -> float:
    return float(ci_high - ci_low)


def coverage_at_p(true_q: float, ci_low: float, ci_high: float) -> float:
    return float(ci_low <= true_q <= ci_high)


def metric_row(
    true_q: float,
    pred_q: float,
    ci_low: float | None = None,
    ci_high: float | None = None,
) -> dict[str, float | bool]:
    finite = math.isfinite(true_q) and math.isfinite(pred_q)
    finite_ci = (
        ci_low is not None
        and ci_high is not None
        and math.isfinite(ci_low)
        and math.isfinite(ci_high)
        and ci_low <= ci_high
    )
    if not finite:
        return {
            "AE": float("nan"),
            "SE": float("nan"),
            "bias": float("nan"),
            "RAE": float("nan"),
            "KLD": float("nan"),
            "CI_SIZE": float("nan"),
            "COVERED": float("nan"),
            "finite": False,
        }
    return {
        "AE": ae(true_q, pred_q),
        "SE": se(true_q, pred_q),
        "bias": bias(true_q, pred_q),
        "RAE": rae(true_q, pred_q),
        "KLD": kld(true_q, pred_q),
        "CI_SIZE": ci_size(ci_low, ci_high) if finite_ci else float("nan"),  # type:ignore[invalid-argument-type]
        "COVERED": coverage_at_p(true_q, ci_low, ci_high) if finite_ci else float("nan"),  # type:ignore[invalid-argument-type]
        "finite": True,
    }
