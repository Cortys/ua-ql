import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, gammaln

MET = ["AE", "KLD", "coverage", "width"]
RNG = np.random.default_rng


def channel(c, d):
    a = np.full((c, c), (1 - d) / (c - 1))
    np.fill_diagonal(a, d)
    return a


def acc(p, f):
    """Fit class shares on the simplex, including for rank-deficient channels."""
    c = len(f)

    def objective(q):
        e = q @ p - f
        return e @ e, 2 * p @ e

    res = minimize(
        objective,
        np.ones(c) / c,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * c,
        constraints={"type": "eq", "fun": lambda q: q.sum() - 1, "jac": lambda q: np.ones(c)},
        options={"ftol": 1e-13},
    )
    q = res.x.clip(0)
    q /= q.sum()
    grad = objective(q)[1]
    # The simplex first-order gap certifies the objective even for nonunique fits.
    gap = grad @ q - grad.min()
    if not res.success or not gap < 1e-6:
        raise RuntimeError(f"ACC fit failed ({res.message}, gap={gap})")
    return q


def sample(a, k, n, rng, method="informed"):
    # Auxiliary population prevalence, integrated out by Exact.
    c, m = len(k), sum(k)
    p = a / a.sum(1, keepdims=True)
    if method == "uniform":
        # DM(1) is flat over compositions for each column.
        t = np.stack([rng.multinomial(int(v), rng.dirichlet(np.ones(c), n)) for v in k], axis=2)
    else:
        q = (1 + m * acc(p, k / m)) / (m + c) if m else np.ones(c) / c
        strength = m * (np.trace(p) / c - 1 / c) ** 2
        b = (c + strength) * q
        z = rng.dirichlet(b, n)
        pred = z @ p
        t = np.stack([rng.multinomial(int(v), z * p[:, j] / pred[:, j, None]) for j, v in enumerate(k)], axis=2)
    x = t.sum(2)
    r = np.arange(m + 1)
    f = gammaln(r + 1)

    def rising(h):
        return gammaln(h + r) - gammaln(h)

    lw = np.zeros(n)
    if method != "uniform":
        lw = np.log(pred) @ k - np.log(z) @ (b - 1)
    for i in range(c):
        lw -= rising(a[i].sum())[x[:, i]]
        if method == "uniform":
            lw += f[x[:, i]]
        for j in range(c):
            v = rising(a[i, j])
            v -= f if method == "uniform" else r * np.log(p[i, j])
            lw += v[t[:, i, j]]
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return x, w


def marginal(x, w, m):
    return np.array([np.bincount(v, w, minlength=m + 1) for v in x.T])


def summary(h, bcc=False):
    c, m = len(h), h.shape[1] - 1
    r = np.arange(m + 1)
    if not bcc:
        ends = np.array([np.searchsorted(v.cumsum(), [0.025, 0.975]) for v in h])
        return np.vstack([h @ r, ends.T]) / m
    lo = np.zeros((2, c))
    hi = lo + 1
    for _ in range(24):
        mid = (lo + hi) / 2
        below = (betainc(r + 1, m + c - r - 1, mid[:, :, None]) * h).sum(2) < np.array([[0.025], [0.975]])
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.vstack([(h @ r + 1) / (m + c), hi])


def score(y, s):
    p, l, u = s

    def smooth(x):
        z = x.clip(1e-12)
        return z / z.sum()

    a = smooth(y)
    return [abs(p - y).mean(), a @ np.log(a / smooth(p)), ((l <= y) & (y <= u)).mean(), (u - l).mean()]
