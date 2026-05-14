from __future__ import annotations
from typing import Any

from sklearn.base import clone

from quapy.method import aggregative, confidence, non_aggregative


def make_quantifier(method_name: str, classifier, config: dict):
    methods_cfg: dict[str, Any] = config.get("methods", {})
    method_cfg: dict[str, Any] = methods_cfg.get(method_name, {}).copy()

    while "inherit_from" in method_cfg:
        inherit_from = method_cfg.pop("inherit_from")
        method_cfg = {**methods_cfg.get(inherit_from, {}), **method_cfg}

    if "method" in method_cfg:
        method_name = method_cfg["method"]

    if method_name == "cc":
        return aggregative.CC(classifier=clone(classifier), fit_classifier=True)
    if method_name == "acc":
        return aggregative.ACC(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            norm=method_cfg.get("norm", "clip"),
        )
    if method_name == "pcc":
        return aggregative.PCC(classifier=clone(classifier), fit_classifier=True)
    if method_name == "pacc":
        return aggregative.PACC(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            norm=method_cfg.get("norm", "clip"),
        )
    if method_name == "bayesian_cc":
        return confidence.BayesianCC(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            num_warmup=int(method_cfg.get("num_warmup", 200)),
            num_samples=int(method_cfg.get("num_samples", 500)),
            mcmc_seed=int(method_cfg.get("mcmc_seed", 0)),
            backend=method_cfg.get("backend", "nuts"),
            cache_posteriors=bool(method_cfg.get("cache_posteriors", False)),
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
            posterior_conditional_samples=int(method_cfg.get("posterior_conditional_samples", 4096)),
            posterior_seed=int(method_cfg.get("posterior_seed", 0)),
        )
    if method_name == "mm":
        return non_aggregative.MaximumLikelihoodPrevalenceEstimation()
    if method_name == "pushdown_acc":
        return confidence.PushdownACC(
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
            transfer_epsilon=float(method_cfg.get("transfer_epsilon", 0.0)),
            transfer_distance=method_cfg.get("transfer_distance", "fisher"),
        )

    raise ValueError(f"unsupported method key: {method_name}")
