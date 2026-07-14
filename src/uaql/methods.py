from __future__ import annotations
from typing import Any

import numpy as np
from sklearn.base import clone

from quapy.method import aggregative, confidence, non_aggregative
from quapy.method.base import BaseQuantifier


def round_quant(quant: np.ndarray, tuple_size: int) -> np.ndarray:
    if tuple_size <= 0:
        raise ValueError("tuple_size must be a positive integer")

    quant_arr = np.asarray(quant, dtype=float)
    if quant_arr.ndim == 0:
        raise ValueError("quant must have at least one dimension")

    is_1d = quant_arr.ndim == 1
    quant_2d = quant_arr[None, :] if is_1d else quant_arr
    if not np.isfinite(quant_2d).all():
        raise ValueError("quant must contain only finite values")

    quant_2d = np.clip(quant_2d, 0.0, None)
    totals = quant_2d.sum(axis=-1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("quant rows must have positive sum")
    quant_2d = quant_2d / totals

    rescaled_quant = quant_2d * tuple_size
    floored_counts = np.floor(rescaled_quant)
    missing = (tuple_size - floored_counts.sum(axis=-1)).astype(int)
    diff_quant = rescaled_quant - floored_counts

    diff_order = np.argsort(-diff_quant, axis=-1, kind="stable")
    diff_ranks = np.empty_like(diff_order)
    np.put_along_axis(
        diff_ranks,
        diff_order,
        np.broadcast_to(np.arange(diff_order.shape[-1]), diff_order.shape),
        axis=-1,
    )

    rounded_counts = floored_counts + (diff_ranks < missing[..., None])
    rounded_quant = rounded_counts / tuple_size

    return rounded_quant[0] if is_1d else rounded_quant


class DiscretizedQuantifier(BaseQuantifier):
    def __init__(self, quantifier: BaseQuantifier):
        self.quantifier = quantifier

    def fit(self, X, y):
        self.quantifier.fit(X, y)
        return self

    def predict(self, X):
        return round_quant(self.quantifier.predict(X), tuple_size=len(X))

    @property
    def classes_(self):
        return self.quantifier.classes_

    def __getattr__(self, name: str):
        quantifier = self.__dict__.get("quantifier")
        if quantifier is None:
            raise AttributeError(name)
        return getattr(quantifier, name)


def _maybe_discretized(quantifier: BaseQuantifier, method_cfg: dict[str, Any]) -> BaseQuantifier:
    if bool(method_cfg.get("discretize", False)):
        return DiscretizedQuantifier(quantifier)
    return quantifier


def make_quantifier(method_name: str, classifier, config: dict):
    methods_cfg: dict[str, Any] = config.get("methods", {})
    method_cfg: dict[str, Any] = methods_cfg.get(method_name, {}).copy()
    evaluation_cfg: dict[str, Any] = config.get("evaluation", {})

    while "inherit_from" in method_cfg:
        inherit_from = method_cfg.pop("inherit_from")
        method_cfg = {**methods_cfg.get(inherit_from, {}), **method_cfg}

    if "method" in method_cfg:
        method_name = method_cfg["method"]

    if method_name == "cc":
        return aggregative.CC(classifier=clone(classifier), fit_classifier=True)
    if method_name == "acc":
        return _maybe_discretized(
            aggregative.ACC(
                classifier=clone(classifier),
                fit_classifier=True,
                val_split=method_cfg["val_split"],
                norm=method_cfg.get("norm", "clip"),
            ),
            method_cfg,
        )
    if method_name == "pcc":
        return aggregative.PCC(classifier=clone(classifier), fit_classifier=True)
    if method_name == "pacc":
        return _maybe_discretized(
            aggregative.PACC(
                classifier=clone(classifier),
                fit_classifier=True,
                val_split=method_cfg["val_split"],
                norm=method_cfg.get("norm", "clip"),
            ),
            method_cfg,
        )
    if method_name == "bayesian_cc":
        return confidence.BayesianCC(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            num_warmup=int(method_cfg.get("num_warmup", 200)),
            num_samples=int(method_cfg.get("num_samples", 500)),
            mcmc_seed=int(method_cfg.get("mcmc_seed", 0)),
            confidence_level=float(method_cfg.get("confidence_level", evaluation_cfg.get("confidence_level", 0.95))),
            region=method_cfg.get("region", "intervals"),
            backend=method_cfg.get("backend", "nuts"),
            cache_posteriors=bool(method_cfg.get("cache_posteriors", False)),
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
            posterior_conditional_samples=int(method_cfg.get("posterior_conditional_samples", 4096)),
            posterior_seed=int(method_cfg.get("posterior_seed", 0)),
        )
    if method_name == "mm":
        return non_aggregative.MaximumLikelihoodPrevalenceEstimation()
    if method_name == "pushdown_acc":
        posterior_support = method_cfg.get("posterior_support")
        if posterior_support == "finite_sample":
            pushdown_cls = confidence.FiniteSamplePushdownACC
        elif posterior_support == "discrete":
            pushdown_cls = confidence.DiscretePushdownACC
        else:
            pushdown_cls = confidence.PushdownACC
        return pushdown_cls(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            beta_prior=float(method_cfg.get("beta_prior", 0.5)),
            denominator_epsilon=float(method_cfg.get("denominator_epsilon", 1e-6)),
            support_strategy=method_cfg.get("support_strategy", "clip"),
            summary=method_cfg.get("summary", "mean"),
            num_posterior_samples=int(method_cfg.get("num_posterior_samples", 20000)),
            posterior_seed=int(method_cfg.get("posterior_seed", 0)),
            sampling_backend=method_cfg.get("sampling_backend", "auto"),
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
            confidence_level=float(method_cfg.get("confidence_level", evaluation_cfg.get("confidence_level", 0.95))),
            region=method_cfg.get("region", "hpd"),
            transfer_epsilon=float(method_cfg.get("transfer_epsilon", 0.0)),
            transfer_distance=method_cfg.get("transfer_distance", "fisher"),
        )
    if method_name == "pushdown_pacc":
        return confidence.PushdownPACC(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            beta_prior=float(method_cfg.get("beta_prior", 0.5)),
            denominator_epsilon=float(method_cfg.get("denominator_epsilon", 1e-6)),
            support_strategy=method_cfg.get("support_strategy", "clip"),
            summary=method_cfg.get("summary", "mean"),
            num_posterior_samples=int(method_cfg.get("num_posterior_samples", 20000)),
            posterior_seed=int(method_cfg.get("posterior_seed", 0)),
            sampling_backend=method_cfg.get("sampling_backend", "auto"),
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
            confidence_level=float(method_cfg.get("confidence_level", evaluation_cfg.get("confidence_level", 0.95))),
            region=method_cfg.get("region", "hpd"),
            transfer_epsilon=float(method_cfg.get("transfer_epsilon", 0.0)),
            transfer_distance=method_cfg.get("transfer_distance", "fisher"),
        )

    raise ValueError(f"unsupported method key: {method_name}")
