from __future__ import annotations

from sklearn.base import clone

from quapy.method import aggregative, confidence, non_aggregative


def make_quantifier(method_name: str, classifier, config: dict):
    methods_cfg = config.get("methods", {})
    method_cfg = methods_cfg.get(method_name, {})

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
    if method_name == "pushdown_acc":
        return confidence.PushdownACC(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            beta_prior_alpha=float(method_cfg.get("beta_prior_alpha", 1.0)),
            beta_prior_beta=float(method_cfg.get("beta_prior_beta", 1.0)),
            denominator_epsilon=float(method_cfg.get("denominator_epsilon", 1e-6)),
            support_strategy=method_cfg.get("support_strategy", "clip"),
            summary=method_cfg.get("summary", "mean"),
            num_posterior_samples=int(method_cfg.get("num_posterior_samples", 20000)),
            posterior_seed=int(method_cfg.get("posterior_seed", 0)),
            sampling_backend=method_cfg.get("sampling_backend", "auto"),
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
        )
    if method_name == "pushdown_pacc":
        return confidence.PushdownPACC(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            beta_prior_alpha=float(method_cfg.get("beta_prior_alpha", 1.0)),
            beta_prior_beta=float(method_cfg.get("beta_prior_beta", 1.0)),
            denominator_epsilon=float(method_cfg.get("denominator_epsilon", 1e-6)),
            support_strategy=method_cfg.get("support_strategy", "clip"),
            summary=method_cfg.get("summary", "mean"),
            num_posterior_samples=int(method_cfg.get("num_posterior_samples", 20000)),
            posterior_seed=int(method_cfg.get("posterior_seed", 0)),
            sampling_backend=method_cfg.get("sampling_backend", "auto"),
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
        )
    if method_name == "pushdown_acc_discrete":
        return confidence.PushdownACCDiscrete(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            beta_prior_alpha=float(method_cfg.get("beta_prior_alpha", 1.0)),
            beta_prior_beta=float(method_cfg.get("beta_prior_beta", 1.0)),
            denominator_epsilon=float(method_cfg.get("denominator_epsilon", 1e-6)),
            support_strategy=method_cfg.get("support_strategy", "truncate"),
            n_grid_tpr=int(method_cfg.get("n_grid_tpr", 200)),
            n_grid_fpr=int(method_cfg.get("n_grid_fpr", 200)),
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
            grid_strategy=method_cfg.get("grid_strategy", "midpoint"),
            integration_mode=method_cfg.get("integration_mode", "density"),
        )
    if method_name == "pushdown_pacc_discrete":
        return confidence.PushdownPACCDiscrete(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            beta_prior_alpha=float(method_cfg.get("beta_prior_alpha", 1.0)),
            beta_prior_beta=float(method_cfg.get("beta_prior_beta", 1.0)),
            denominator_epsilon=float(method_cfg.get("denominator_epsilon", 1e-6)),
            support_strategy=method_cfg.get("support_strategy", "truncate"),
            n_grid_tpr=int(method_cfg.get("n_grid_tpr", 200)),
            n_grid_fpr=int(method_cfg.get("n_grid_fpr", 200)),
            q_grid_size=None if method_cfg.get("q_grid_size") is None else int(method_cfg.get("q_grid_size", 1001)),
            grid_strategy=method_cfg.get("grid_strategy", "midpoint"),
            integration_mode=method_cfg.get("integration_mode", "density"),
        )
    if method_name == "bayesian_cc_discrete":
        return confidence.BayesianCCDiscrete(
            classifier=clone(classifier),
            fit_classifier=True,
            val_split=method_cfg["val_split"],
            q_grid_size=int(method_cfg.get("q_grid_size", 1001)),
            q_prior=method_cfg.get("q_prior", "uniform"),
            q_prior_alpha=float(method_cfg.get("q_prior_alpha", 1.0)),
            q_prior_beta=float(method_cfg.get("q_prior_beta", 1.0)),
            log_space=bool(method_cfg.get("log_space", True)),
            posterior_conditional_samples=int(method_cfg.get("posterior_conditional_samples", 4096)),
            posterior_seed=int(method_cfg.get("posterior_seed", 0)),
            sampling_backend=method_cfg.get("sampling_backend", "auto"),
        )

    raise ValueError(f"unsupported method key: {method_name}")
