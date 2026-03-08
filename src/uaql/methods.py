from __future__ import annotations

from sklearn.base import clone

from quapy.method import aggregative, confidence, non_aggregative


PHASE2_METHODS = {"pushdown_acc", "pushdown_acc_discrete", "bayesian_cc_discrete"}


def make_quantifier(method_name: str, classifier, config: dict):
    methods_cfg = config.get("methods", {})
    method_cfg = methods_cfg.get(method_name, {})

    if method_name in PHASE2_METHODS:
        raise NotImplementedError(f"{method_name} is reserved for Phase 2/3 and not implemented in Phase 1")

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
        )
    if method_name == "mm":
        return non_aggregative.MaximumLikelihoodPrevalenceEstimation()

    raise ValueError(f"unsupported method key: {method_name}")
