"""Finite-target multiclass benchmark for four or more classes."""

import json

import numpy as np
from quapy.method.multiclass import Exact, acc, direct_convolution, exact_rows, grid, marginal, sample, summary

from .common import MET, RESULTS, RNG, score
from .uci import acc as face_acc, real

OUT = RESULTS / "benchmark"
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
                s = summary(direct_convolution(cal + prior, k), prior == 1)
            info.update(source="exact")
        else:
            prior = 0.5 if method == "FS" else 1
            ref = summary(direct_convolution(cal + prior, k), prior == 1) if name == "hcv" else None
            approx, u, v, log = infer(cal, k, prior, [DATA.index(name), seed, i], ref)
            attempts.extend(dict(**info, **r, final=j == len(log) - 1, targets=len(ids)) for j, r in enumerate(log))
            if name in FILTERED_IS:
                # The adaptive estimate is retained separately for comparison.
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
