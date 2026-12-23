"""Finite-target multiclass benchmark. Four or more classes."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from journal.exact import Exact, grid
from journal.importance_study.study import MET, RNG, acc, marginal, sample, score, summary
from journal.run import acc as face_acc, real

OUT = Path(__file__).resolve().parent
DATA = [
    "digits",
    "hand_digits",
    "letter",
    "hcv",
    "satellite",
    "dry-bean",
    "image_seg",
    "obesity",
    "isolet",
    "page_block",
    "nursery",
    "shuttle",
    "yeast",
    "wine-quality",
    "poker_hand",
    "abalone",
    "chess",
]
M = 25
FILTERED_IS = ("wine-quality", "poker_hand", "abalone", "chess")


def design(job):
    name, seed = job
    assert (Path.home() / f"quapy_data/uci_multiclass/{name}.pkl").is_file()
    cal, pool, meta = real(name, seed)
    c = len(cal)
    assert pool.sum(1).min() >= M
    if c <= 4:
        rng = RNG(seed)
        y = grid(M, c) if c == 3 else grid(M, c)[rng.choice(len(grid(M, c)), 64, replace=False)]
        reps = 25
    else:
        rng = RNG([722, DATA.index(name), seed])
        y = np.array([rng.multinomial(M, rng.dirichlet(np.ones(c))) for _ in range(24)])
        reps = 5
    targets = np.repeat(y, reps, axis=0)
    pred = np.array([sum(rng.multivariate_hypergeometric(row, int(n)) for row, n in zip(pool, t)) for t in targets])
    keys, idx = np.unique(pred, axis=0, return_inverse=True)
    jobs = [(name, seed, i, cal, k, reps, np.flatnonzero(idx == i), targets[idx == i]) for i, k in enumerate(keys)]
    return dict(
        dataset=name,
        seed=seed,
        C=c,
        histograms=len(keys),
        calibration=json.dumps(cal.tolist()),
        pool=json.dumps(pool.tolist()),
        **meta,
    ), jobs


def exact_hcv(a, k):
    """Truncated positive convolution of row Dirichlet-multinomial probabilities."""
    shape = tuple(k + 1)
    t = np.indices(shape).reshape(4, -1)
    n = t.sum(0)
    # All pairs of row allocations with coordinatewise sum at most k.
    left = right = np.zeros(1, dtype=int)
    for size in shape:
        i, j = np.tril_indices(size)
        left = (left[:, None] * size + j).ravel()
        right = (right[:, None] * size + (i - j)).ravel()
    dest = left + right

    def conv(x, y):
        return np.bincount(dest, x[left] * y[right], minlength=len(n))

    rows = []
    for row in a:
        logmass = gammaln(n + 1) + gammaln(row.sum()) - gammaln(row.sum() + n)
        for v, r in zip(row, t):
            logmass += gammaln(v + r) - gammaln(v) - gammaln(r + 1)
        rows.append(np.exp(logmass))
    pairs = [conv(*rows[:2]), conv(*rows[2:])]
    h = []
    for i, row in enumerate(rows):
        rest = conv(rows[i ^ 1], pairs[1 - i // 2])
        h.append(np.bincount(n, row * rest[::-1], minlength=sum(k) + 1))
    totals = np.sum(h, axis=1)
    np.testing.assert_allclose(totals, totals[0], rtol=1e-11, atol=0)
    return np.array(h) / totals[:, None]


def infer(cal, k, prior, key, reference):
    bcc = prior == 1
    budgets = [4096, 16384, 65536]
    if reference is not None:
        # Exact results are available. Audit a fixed systematic subset at higher budgets.
        budgets = [4096, 16384] + ([65536, 262144] if key[-1] % 50 == 0 else [])
    log = []
    for n in budgets:
        hs, ess = [], []
        for j in range(2):
            x, w = sample(cal + prior, k, n, RNG([921, *key, n, j]))
            hs.append(marginal(x, w, M))
            ess.append(1 / (w @ w))
        u, v = [summary(h, bcc) for h in hs]
        s = summary(np.mean(hs, axis=0), bcc)
        delta = abs(u - v)
        fail = min(ess) < 20 or delta[0].mean() > 0.01
        row = {
            "n": n,
            "ess0": ess[0],
            "ess1": ess[1],
            "ess": min(ess),
            "mean_mc": delta[0].mean(),
            "end_mc": delta[1:].mean(),
            "tv": abs(hs[0] - hs[1]).sum(1).mean() / 2,
            "failed": fail,
        }
        if reference is not None:
            err = abs(s - reference)
            row.update(mean_err=err[0].mean(), end_err=err[1:].mean())
        log.append(row)
        if not fail:
            break
    return s, u, v, log


def evaluate(job):
    name, seed, i, cal, k, reps, ids, targets = job
    base = {"dataset": name, "seed": seed, "histogram": i, "C": len(k), "K": " ".join(map(str, k))}
    A = cal / cal.sum(1, keepdims=True)
    point = {"CC": k / M, "ACC": (face_acc if len(k) <= 4 else acc)(A, k / M)}
    rows, attempts = [], []
    for method in ("CC", "ACC", "FS", "BCC"):
        info = dict(**base, method=method)
        if method in point:
            s = [point[method]] * 3
            info.update(source="point")
        elif len(k) <= 4 and name != "hcv":
            prior = 0.5 if method == "FS" else 1
            if len(k) == 3:
                s = Exact(cal, M, prior).summary(k, prior == 1)
            else:
                s = summary(exact_hcv(cal + prior, k), prior == 1)
            info.update(source="exact")
        else:
            prior = 0.5 if method == "FS" else 1
            ref = summary(exact_hcv(cal + prior, k), prior == 1) if name == "hcv" else None
            approx, u, v, log = infer(cal, k, prior, [DATA.index(name), seed, i], ref)
            attempts.extend(dict(**info, **r, final=j == len(log) - 1, targets=len(ids)) for j, r in enumerate(log))
            if name in FILTERED_IS:
                # The adaptive estimate is retained separately for comparison.
                from journal.multiclass.extension.quadrature import exact_rows

                ref = summary(exact_rows(cal + prior, k), prior == 1)
            s = ref if ref is not None else approx
            info.update(**log[-1], source="exact" if ref is not None else "IS", retries=len(log) - 1)
        for tid, y in zip(ids, targets):
            row = dict(**info, target=tid, composition=tid // reps, repeat=tid % reps, J=" ".join(map(str, y)))
            metrics = MET[:2] if method in point else MET
            row.update(zip(metrics, score(y / M, s)))
            if "n" in info:
                for label, est in [("batch0", u), ("batch1", v), ("IS", approx)]:
                    row.update(zip([label + "_" + m for m in MET], score(y / M, est)))
            rows.append(row)
    return rows, attempts


def run():
    with ProcessPoolExecutor(12) as pool:
        designs = list(pool.map(design, [(name, s) for name in DATA for s in range(3)]))
        pd.DataFrame([meta for meta, _ in designs]).to_csv(OUT / "design.csv", index=False)
        jobs = [job for _, group in designs for job in group]
        RNG(445).shuffle(jobs)
        rows, attempts = [], []
        for j, (r, a) in enumerate(pool.map(evaluate, jobs)):
            rows.extend(r)
            attempts.extend(a)
            if j % 200 == 0:
                print(j, len(jobs), flush=True)
    for name, data, keys in [
        ("results", rows, ["target", "method"]),
        ("attempts", attempts, ["histogram", "method", "n"]),
    ]:
        pd.DataFrame(data).sort_values(["dataset", "seed"] + keys).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    run()
