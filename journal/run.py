from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from quapy.data.datasets import fetch_UCIMulticlassLabelledCollection
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from journal.exact import Exact, cost, grid

OUT = Path(__file__).parent / "output"
REAL = ["academic-success", "cmc", "connect-4", "mhr", "molecular", "phishing", "waveform-v1"]


def acc(A, q):
    # Project onto the convex hull by affine least squares on every face.
    c = len(A)
    best = np.inf
    for size in range(c, 0, -1):
        for face in combinations(range(c), size):
            rows = A[list(face)]
            x = np.linalg.lstsq((rows[:-1] - rows[-1]).T, q - rows[-1], rcond=None)[0]
            x = np.r_[x, 1 - x.sum()]
            if min(x) < -1e-10:
                continue
            x = x.clip(0)
            x /= x.sum()
            err = np.sum((x @ rows - q) ** 2)
            if err < best - 1e-15:
                best = err
                answer = np.zeros(c)
                answer[list(face)] = x
    return answer


def cast(p, m):
    x = p * m
    n = np.floor(x).astype(int)
    n[np.argsort(n - x, kind="stable")[: m - n.sum()]] += 1
    return n / m


def real(name, seed):
    data = fetch_UCIMulticlassLabelledCollection(name, standardize=False)
    X, y = data.Xy
    train, other = train_test_split(np.arange(len(y)), stratify=y, random_state=seed)
    # Reserve one quarter as test, split remaining three quarters 2:1.
    train, val = train_test_split(train, test_size=1 / 3, stratify=y[train], random_state=seed)
    scaler = StandardScaler().fit(X[train])
    model = LogisticRegression(max_iter=1000, random_state=seed).fit(scaler.transform(X[train]), y[train])

    def counts(idx):
        return confusion_matrix(y[idx], model.predict(scaler.transform(X[idx])))

    path = Path.home() / f"quapy_data/uci_multiclass/{name}.pkl"
    return (
        counts(val),
        counts(other),
        {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "train": np.bincount(y[train]).tolist(),
            "iterations": int(model.n_iter_.max()),
        },
    )


def run(job):
    name, seed = job
    start = perf_counter()
    c, m, reps = 3, 25, 25
    rng = np.random.default_rng(seed)
    cal, pool, meta = real(name, seed)
    assert pool.sum(1).min() >= m
    draw = rng.multivariate_hypergeometric
    J = np.repeat(grid(m, c), reps, axis=0)
    K = np.array([sum(draw(row, int(n)) for row, n in zip(pool, j)) for j in J])
    keys, idx = np.unique(K, axis=0, return_inverse=True)
    A = cal / cal.sum(1, keepdims=True)
    meta.update(
        cal=cal.tolist(),
        pool=pool.tolist(),
        condition=float(np.linalg.cond(A)),
        unique=len(keys),
        tables=sum(map(cost, keys)),
        setup=perf_counter() - start,
    )
    frame = pd.DataFrame({"dataset": name, "seed": seed, "repeat": np.tile(np.arange(reps), len(J) // reps)})
    for i in range(c):
        frame[f"J{i}"], frame[f"K{i}"] = J[:, i], K[:, i]
    times = {}
    for method in ["CC", "ACC", "Cast", "FS", "BCC"]:
        t = perf_counter()
        if method == "CC":
            P = keys / m
        elif method == "ACC":
            adjusted = P = np.array([acc(A, k / m) for k in keys])
        elif method == "Cast":
            P = np.array([cast(p, m) for p in adjusted])
        else:
            model = Exact(cal, m, 1 if method == "BCC" else 0.5)
            P, L, H = np.array([model.summary(k, method == "BCC") for k in keys]).transpose(1, 0, 2)
        times[method] = perf_counter() - t
        p = P[idx]
        assert np.allclose(p.sum(1), 1) and p.min() >= 0
        for i in range(c):
            frame[f"{method}_p{i}"] = p[:, i]
            if method in ("FS", "BCC"):
                frame[f"{method}_lo{i}"], frame[f"{method}_hi{i}"] = L[idx, i], H[idx, i]
        if method in ("FS", "BCC"):
            frame[method + "_coverage"] = ((L[idx] <= J / m) & (J / m <= H[idx])).mean(1)
            frame[method + "_width"] = (H[idx] - L[idx]).mean(1)
        frame[method + "_AE"] = abs(J / m - p).mean(1)

        def smooth(x):
            z = x.clip(1e-12)
            return z / z.sum(1, keepdims=True)

        a, b = smooth(J / m), smooth(p)
        frame[method + "_KLD"] = (a * np.log(a / b)).sum(1)
    stem = OUT / f"{name}_{seed}"
    frame.to_parquet(stem.with_suffix(".parquet"), index=False)
    meta.update(times=times, total=perf_counter() - start)
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(job, meta["total"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    t = perf_counter()
    with ProcessPoolExecutor(4) as executor:
        list(executor.map(run, [(n, s) for n in REAL for s in range(3)]))
    (OUT / "wall_seconds.txt").write_text(str(perf_counter() - t))
