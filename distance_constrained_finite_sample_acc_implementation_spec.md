# Implementation Spec: Distance-Constrained Finite-Sample Bayesian ACC

## 1. Purpose

Implement a finite-sample uncertainty-aware extension of binary ACC in which:

1. validation confusion rates are treated as uncertain;
2. target confusion rates are allowed to differ from validation confusion rates;
3. this difference is bounded by a user-chosen transfer radius `epsilon`;
4. the target prevalence is inferred as a finite count `K_U / n`, not only as a continuous parameter.

The primary target posterior is

\[
p_\varepsilon(K_U=k \mid m_U, D_L)
\propto
p(K_U=k)
\int
p(m_U \mid K_U=k,r_U)
p_\varepsilon(r_U \mid D_L)
\,dr_U.
\]

The corresponding prevalence posterior is

\[
p_\varepsilon(q_U=k/n \mid m_U,D_L)
=
p_\varepsilon(K_U=k \mid m_U,D_L).
\]

---

## 2. Inputs

### Required inputs

| Symbol / name | Meaning |
|---|---|
| `TP` | number of validation positives predicted positive |
| `FN` | number of validation positives predicted negative |
| `FP` | number of validation negatives predicted positive |
| `TN` | number of validation negatives predicted negative |
| `yhat_U` | binary predicted labels on the unlabeled target set |
| `epsilon` | maximum allowed transfer discrepancy between validation and target confusion rates |

### Derived inputs

\[
n = |U|
\]

\[
m_U = \sum_{i=1}^n \hat y_i
\]

\[
a_U = m_U/n
\]

### Recommended optional inputs

| Name | Default | Meaning |
|---|---:|---|
| `a` | `0.5` | first Beta prior parameter for validation rates |
| `b` | `0.5` | second Beta prior parameter for validation rates |
| `distance` | `"fisher"` | distance used for the bounded transfer kernel |
| `n_rate_samples` | e.g. `20_000` | Monte Carlo samples for target confusion rates |
| `alpha` | e.g. `0.05` | posterior summary level only; not used during posterior construction |
| `prior_K` | uniform over `{0,...,n}` | prior over the finite target count |
| `seed` | optional | random seed for reproducibility |

---

## 3. Parameter definitions

Validation/source confusion rates:

\[
r_L=(r_{1,L},r_{0,L})
\]

with

\[
r_{1,L}=P_L(\hat Y=1\mid Y=1)
\]

and

\[
r_{0,L}=P_L(\hat Y=1\mid Y=0).
\]

Target confusion rates:

\[
r_U=(r_{1,U},r_{0,U})
\]

with

\[
r_{1,U}=P_U(\hat Y=1\mid Y=1)
\]

and

\[
r_{0,U}=P_U(\hat Y=1\mid Y=0).
\]

Finite target count and prevalence:

\[
K_U=\sum_{i=1}^n y_i
\]

\[
q_U=K_U/n
\]

where

\[
K_U\in\{0,\dots,n\}.
\]

---

## 4. Validation posterior

Use independent Beta posteriors for the two validation confusion rates:

\[
r_{1,L}\mid D_L
\sim
\mathrm{Beta}(TP+a,FN+b)
\]

\[
r_{0,L}\mid D_L
\sim
\mathrm{Beta}(FP+a,TN+b).
\]

The recommended default is

\[
a=b=1/2.
\]

This corresponds to Jeffreys' prior for a Bernoulli rate.

Sampling step:

```text
draw r1_L ~ Beta(TP + a, FN + b)
draw r0_L ~ Beta(FP + a, TN + b)
set r_L = (r1_L, r0_L)
```

---

## 5. Distance-constrained transfer kernel

Instead of assuming

\[
r_U=r_L,
\]

sample target rates from a bounded transfer kernel:

\[
r_U \sim p_\varepsilon(r_U\mid r_L),
\]

where the support is restricted by

\[
d(r_U,r_L)\le \varepsilon.
\]

Conceptually,

\[
p_\varepsilon(r_U\mid r_L)
=
\frac{
\mu(r_U)\mathbf 1\{d(r_U,r_L)\le \varepsilon\}
}{
\int \mu(v)\mathbf 1\{d(v,r_L)\le \varepsilon\}\,dv
}.
\]

In implementation, this is sampled directly.

---

## 6. Recommended distance: Fisher / Jeffreys distance

For a Bernoulli rate \(p\), define the Fisher-angle transformation

\[
\theta(p)=2\arcsin(\sqrt p).
\]

Then

\[
\theta(p)\in[0,\pi].
\]

For two binary rates \(p\) and \(p'\), the Fisher distance is

\[
d_F(p,p')=
|\theta(p)-\theta(p')|.
\]

For the two-dimensional confusion-rate vector,

\[
d_F(r_U,r_L)
=
\sqrt{
\left[
\theta(r_{1,U})-\theta(r_{1,L})
\right]^2
+
\left[
\theta(r_{0,U})-\theta(r_{0,L})
\right]^2
}.
\]

### Sampling \(r_U\mid r_L\) with Fisher distance

Transform validation rates:

\[
\theta_L=
(\theta(r_{1,L}),\theta(r_{0,L})).
\]

Sample uniformly inside a two-dimensional radius-\(\varepsilon\) ball in \(\theta\)-space:

\[
\rho=\varepsilon\sqrt u,\qquad u\sim\mathrm{Uniform}(0,1)
\]

\[
\phi\sim\mathrm{Uniform}(0,2\pi)
\]

\[
\Delta=(\rho\cos\phi,\rho\sin\phi)
\]

\[
\theta_U=\theta_L+\Delta.
\]

Accept the draw only if

\[
\theta_U\in[0,\pi]^2.
\]

Then transform back:

\[
r_{j,U}=\sin^2(\theta_{j,U}/2),
\qquad j\in\{1,0\}.
\]

### Fisher transfer pseudocode

```text
function sample_target_rates_fisher(r_L, epsilon):
    if epsilon == 0:
        return r_L

    theta_L[0] = 2 * arcsin(sqrt(r_L[0]))
    theta_L[1] = 2 * arcsin(sqrt(r_L[1]))

    repeat:
        u = Uniform(0, 1)
        phi = Uniform(0, 2*pi)

        rho = epsilon * sqrt(u)
        delta = (rho*cos(phi), rho*sin(phi))

        theta_U = theta_L + delta

        if 0 <= theta_U[0] <= pi and 0 <= theta_U[1] <= pi:
            r_U[0] = sin(theta_U[0] / 2)^2
            r_U[1] = sin(theta_U[1] / 2)^2
            return r_U
```

---

## 7. Simpler alternative distance: Euclidean probability distance

A simpler but less invariant option is

\[
d_E(r_U,r_L)
=
\sqrt{
(r_{1,U}-r_{1,L})^2+
(r_{0,U}-r_{0,L})^2
}.
\]

Sampling is the same as above, but directly in probability space:

\[
r_U=r_L+\Delta,
\]

with

\[
\|\Delta\|_2\le\varepsilon,
\]

and reject unless

\[
r_U\in[0,1]^2.
\]

Use this only as a first implementation check or if interpretability in raw probability units is preferred.

---

## 8. Finite-sample target likelihood

Given a candidate true target count

\[
K_U=k,
\]

and target confusion rates

\[
r_U=(r_{1,U},r_{0,U}),
\]

the observed number of positive classifier predictions is

\[
m_U=B_1+B_0
\]

where

\[
B_1\sim\mathrm{Binomial}(k,r_{1,U})
\]

and

\[
B_0\sim\mathrm{Binomial}(n-k,r_{0,U}).
\]

Therefore,

\[
p(m_U\mid K_U=k,r_U)
=
\sum_{j=j_{\min}}^{j_{\max}}
\mathrm{Bin}(j;k,r_{1,U})
\mathrm{Bin}(m_U-j;n-k,r_{0,U}),
\]

with

\[
j_{\min}=\max(0,m_U-(n-k))
\]

and

\[
j_{\max}=\min(k,m_U).
\]

This likelihood should be evaluated in log space for numerical stability.

---

## 9. Primary algorithm: likelihood-weighted finite-grid posterior

This is the recommended implementation.

### Goal

Compute posterior mass over

\[
K_U\in\{0,\dots,n\}.
\]

### Algorithm

```text
input:
    TP, FN, FP, TN
    yhat_U
    epsilon
    a, b
    n_rate_samples
    distance
    prior_K

derive:
    n = length(yhat_U)
    m_U = sum(yhat_U)

initialize:
    log_lik_sum[k] = -infinity for k = 0,...,n

for s = 1,...,n_rate_samples:

    draw r1_L ~ Beta(TP + a, FN + b)
    draw r0_L ~ Beta(FP + a, TN + b)
    set r_L = (r1_L, r0_L)

    draw r_U ~ p_epsilon(r_U | r_L)
        using the selected distance

    for k = 0,...,n:
        log_lik = log p(m_U | K_U = k, r_U)
        log_lik_sum[k] = logaddexp(log_lik_sum[k], log_lik)

for k = 0,...,n:
    log_avg_lik[k] = log_lik_sum[k] - log(n_rate_samples)

    log_posterior_unnormalized[k]
        = log prior_K[k] + log_avg_lik[k]

normalize:
    log_posterior[k]
        = log_posterior_unnormalized[k]
          - logsumexp(log_posterior_unnormalized[0:n])

return:
    q_grid[k] = k / n
    posterior_mass[k] = exp(log_posterior[k])
```

This algorithm approximates

\[
p_\varepsilon(K_U=k\mid m_U,D_L)
\propto
p(K_U=k)
\mathbb E_{r_U\sim p_\varepsilon(r_U\mid D_L)}
\left[
p(m_U\mid K_U=k,r_U)
\right].
\]

---

## 10. Exact rejection-sampling variant

This version is conceptually simple but can be inefficient for large \(n\).

### Algorithm

```text
input:
    TP, FN, FP, TN
    yhat_U
    epsilon
    a, b
    n_accept
    distance
    prior_K

derive:
    n = length(yhat_U)
    m_obs = sum(yhat_U)

initialize:
    accepted_K = empty list
    accepted_q = empty list
    accepted_r_L = empty list
    accepted_r_U = empty list

while number of accepted samples < n_accept:

    draw K ~ prior_K

    draw r1_L ~ Beta(TP + a, FN + b)
    draw r0_L ~ Beta(FP + a, TN + b)
    set r_L = (r1_L, r0_L)

    draw r_U ~ p_epsilon(r_U | r_L)

    draw B1 ~ Binomial(K, r1_U)
    draw B0 ~ Binomial(n - K, r0_U)

    set m_sim = B1 + B0

    if m_sim == m_obs:
        append K to accepted_K
        append K/n to accepted_q
        append r_L to accepted_r_L
        append r_U to accepted_r_U

return:
    accepted_q
    accepted_K
    optionally accepted_r_L, accepted_r_U
```

### When to use

Use exact rejection sampling when:

- \(n\) is small or moderate;
- the observed count is not extremely unlikely;
- you want an easy implementation to compare against an existing rejection sampler.

Use the likelihood-weighted grid algorithm when:

- \(n\) is large;
- rejection acceptance becomes low;
- stable posterior mass over all \(K\) values is desired.

---

## 11. Optional approximation: ACC-transform sampler

This variant is closest to classical uncertain ACC.

For each sampled \(r_U\), compute

\[
q_U=
\frac{a_U-r_{0,U}}{r_{1,U}-r_{0,U}}.
\]

Then keep only valid samples

\[
q_U\in[0,1].
\]

### Algorithm

```text
input:
    TP, FN, FP, TN
    yhat_U
    epsilon
    a, b
    n_samples
    distance

derive:
    n = length(yhat_U)
    m_U = sum(yhat_U)
    a_U = m_U / n

initialize:
    q_samples = empty list

for s = 1,...,n_samples:

    draw r1_L ~ Beta(TP + a, FN + b)
    draw r0_L ~ Beta(FP + a, TN + b)
    set r_L = (r1_L, r0_L)

    draw r_U ~ p_epsilon(r_U | r_L)

    denom = r1_U - r0_U

    if abs(denom) is too small:
        continue

    q = (a_U - r0_U) / denom

    if 0 <= q <= 1:
        append q to q_samples

return:
    q_samples
```

### Status of this variant

This is useful for comparison with ordinary ACC-style uncertainty propagation.

It is not the primary finite-sample algorithm because it treats prevalence as continuous rather than as the finite-grid quantity

\[
q_U\in\{0/n,1/n,\dots,n/n\}.
\]

---

## 12. Posterior summaries

Given posterior mass over the finite grid:

\[
q_k=k/n
\]

and

\[
w_k=p_\varepsilon(K_U=k\mid m_U,D_L),
\]

compute the posterior mean:

\[
\hat q_{\mathrm{mean}}
=
\sum_{k=0}^n q_k w_k.
\]

Compute the posterior CDF:

\[
F(q_k)=\sum_{\ell=0}^k w_\ell.
\]

Compute a central credible interval at level \(1-\alpha\):

\[
q_{\mathrm{lower}}
=
\inf\{q_k:F(q_k)\ge \alpha/2\}
\]

\[
q_{\mathrm{upper}}
=
\inf\{q_k:F(q_k)\ge 1-\alpha/2\}.
\]

The choice of \(\alpha\) is made only here, after the posterior has been constructed.

---

## 13. Required sanity checks

### Check 1: zero transfer radius

Set

\[
\epsilon=0.
\]

Expected behavior:

\[
r_U=r_L
\]

for every draw. The method should reduce to the ordinary uncertainty-aware ACC version without bounded transfer discrepancy.

### Check 2: posterior widening

Run the algorithm for increasing values of `epsilon`.

Expected behavior:

- posterior over \(q_U\) should generally widen;
- posterior mean may shift if the observed target prediction count is better explained by target rates away from the validation rates;
- very large `epsilon` should make validation confusion rates much less informative.

### Check 3: valid probability support

Every sampled target rate must satisfy

\[
0\le r_{1,U}\le 1
\]

and

\[
0\le r_{0,U}\le 1.
\]

For Fisher sampling, this is equivalent to checking

\[
\theta_U\in[0,\pi]^2.
\]

### Check 4: posterior normalization

For the finite-grid posterior, verify that

\[
\sum_{k=0}^n w_k=1
\]

up to numerical tolerance.

### Check 5: deterministic edge cases

If `TP + FN = 0`, then the validation set contains no true positives.

If `FP + TN = 0`, then the validation set contains no true negatives.

The Beta posterior remains defined because of the prior parameters `a` and `b`, but the corresponding rate will be prior-dominated. This should be flagged in diagnostics.

---

## 14. Numerical stability requirements

Evaluate binomial probabilities in log space.

Use

```text
logaddexp
```

to accumulate likelihoods over Monte Carlo samples.

Use

```text
logsumexp
```

to normalize posterior masses.

Clip probabilities only inside numerical log evaluations, e.g.

```text
p_clipped = min(max(p, tiny), 1 - tiny)
```

where `tiny` may be around `1e-12`.

Do not clip sampled rates themselves unless necessary to correct floating-point roundoff.

---

## 15. Recommended default configuration

```text
a = 0.5
b = 0.5
distance = "fisher"
prior_K = uniform over {0, ..., n}
n_rate_samples = 20_000 or larger
alpha = 0.05
```

Start with a small grid of transfer radii, for example:

```text
epsilon in {0, 0.025, 0.05, 0.10, 0.20}
```

For Fisher distance, `epsilon` is measured in Fisher-angle units, not raw probability units.

---

## 16. Minimal output object

The implementation should return at least:

| Name | Meaning |
|---|---|
| `q_grid` | array `[0/n, 1/n, ..., n/n]` |
| `posterior_mass` | posterior probability for each grid point |
| `posterior_mean` | posterior expected prevalence |
| `posterior_median` | posterior median prevalence |
| `credible_interval` | central credible interval at level `1-alpha` |
| `epsilon` | transfer radius used |
| `distance` | distance used |
| `n_rate_samples` | number of Monte Carlo rate samples |

Recommended diagnostics:

| Name | Meaning |
|---|---|
| `m_U` | observed number of positive target predictions |
| `n` | target-set size |
| `validation_counts` | `TP`, `FN`, `FP`, `TN` |
| `prior_params` | `a`, `b` |
| `normalization_error` | absolute error in posterior mass sum |
| `rate_samples_summary` | optional summaries of sampled `r_L` and `r_U` |
| `transfer_acceptance_rate` | relevant if transfer sampling uses rejection near boundaries |

---

## 17. Core implementation invariant

The implementation must obey this ordering:

```text
draw r_L from validation posterior
draw r_U from bounded transfer kernel around that r_L
use r_U for target prevalence inference
summarize q_U posterior
```

It must not instead do this:

```text
estimate a fixed r_L_hat
constrain r_U around r_L_hat only
ignore posterior uncertainty in r_L
```

The entire point of the method is to keep validation uncertainty and transfer uncertainty distinct until both have been propagated to the finite target prevalence posterior.

---

## 18. Short reference pseudocode

```text
function distance_constrained_finite_sample_acc(
    TP, FN, FP, TN,
    yhat_U,
    epsilon,
    a = 0.5,
    b = 0.5,
    distance = "fisher",
    n_rate_samples = 20000,
    alpha = 0.05,
    prior_K = uniform
):

    n = length(yhat_U)
    m = sum(yhat_U)

    for k in 0,...,n:
        log_lik_sum[k] = -infinity

    for s in 1,...,n_rate_samples:

        r1_L = Beta(TP + a, FN + b)
        r0_L = Beta(FP + a, TN + b)
        r_L = (r1_L, r0_L)

        if distance == "fisher":
            r_U = sample_target_rates_fisher(r_L, epsilon)
        else if distance == "euclidean":
            r_U = sample_target_rates_euclidean(r_L, epsilon)

        for k in 0,...,n:
            log_lik = log_convolution_binomial_likelihood(
                m = m,
                n = n,
                k = k,
                r1 = r_U[0],
                r0 = r_U[1]
            )

            log_lik_sum[k] = logaddexp(log_lik_sum[k], log_lik)

    for k in 0,...,n:
        log_avg_lik[k] = log_lik_sum[k] - log(n_rate_samples)
        log_post_unnorm[k] = log(prior_K[k]) + log_avg_lik[k]

    log_post = log_post_unnorm - logsumexp(log_post_unnorm)

    posterior_mass = exp(log_post)
    q_grid = [k/n for k in 0,...,n]

    posterior_mean = sum(q_grid[k] * posterior_mass[k] for k in 0,...,n)
    posterior_median = finite_grid_quantile(q_grid, posterior_mass, 0.5)

    lower = finite_grid_quantile(q_grid, posterior_mass, alpha/2)
    upper = finite_grid_quantile(q_grid, posterior_mass, 1-alpha/2)

    return {
        q_grid,
        posterior_mass,
        posterior_mean,
        posterior_median,
        credible_interval = (lower, upper),
        epsilon,
        distance,
        n_rate_samples
    }
```

---

## 19. Interpretation of `epsilon`

`epsilon` is not a posterior credibility level.

It is a modeling assumption about the maximum allowed transfer mismatch between validation and target confusion behavior.

`alpha` is only used afterward to summarize the already-constructed posterior.

For

\[
\epsilon=0,
\]

the method assumes exact transfer of validation rates to target rates.

For larger

\[
\epsilon,
\]

the method permits increasing violation of the standard ACC transfer assumption.

