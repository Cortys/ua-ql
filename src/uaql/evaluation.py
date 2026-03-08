from __future__ import annotations

import math


def ae(true_q: float, pred_q: float) -> float:
    return float(abs(pred_q - true_q))


def se(true_q: float, pred_q: float) -> float:
    return float((pred_q - true_q) ** 2)


def bias(true_q: float, pred_q: float) -> float:
    return float(pred_q - true_q)


def metric_row(true_q: float, pred_q: float) -> dict[str, float | bool]:
    finite = math.isfinite(true_q) and math.isfinite(pred_q)
    if not finite:
        return {"AE": float("nan"), "SE": float("nan"), "bias": float("nan"), "finite": False}
    return {
        "AE": ae(true_q, pred_q),
        "SE": se(true_q, pred_q),
        "bias": bias(true_q, pred_q),
        "finite": True,
    }
