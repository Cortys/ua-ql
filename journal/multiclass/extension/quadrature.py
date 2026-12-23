"""Gauss-Jacobi integration of each row factor through the target degree."""

from ctypes import CDLL, c_int
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import eigh_tridiagonal


@lru_cache(None)
def rule(total, nodes=13):
    # Shifted Jacobi rule for Beta(1, total-1). Eigenvector weights sum to one.
    a = total - 2
    n = np.arange(nodes, dtype=float)
    u = 2 * n + a
    diag = (1 - a * a / (u * (u + 2))) / 2
    off = (n * (n + a) / (u * np.sqrt(np.maximum(1, u * u - 1))))[1:]
    roots, v = eigh_tridiagonal(diag, off, lapack_driver="stev")
    return roots.copy(), v[0] ** 2


@lru_cache(None)
def kernel():
    # Load a private build so the scripts do not need a platform-specific binary.
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "convolve.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp-simd",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("convolve.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        f = CDLL(str(library)).multiply
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    f.argtypes = [
        c_int,
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
        array,
        c_int,
        array,
        array,
        c_int,
        array,
        array,
    ]
    f.restype = None
    return f


def exact_rows(a, k):
    if (
        k.ndim != 1
        or not np.issubdtype(k.dtype, np.integer)
        or not 1 <= k.sum() <= 100
        or k.min() < 0
        or a.shape != (len(k), len(k))
        or not np.isfinite(a).all()
        or a.min() <= 0
        or a.sum(1).min() <= 2
    ):
        raise ValueError(
            "Expected 1 to 100 predictions and a positive square calibration matrix with row sums above two"
        )
    from math import prod

    size = prod(int(v) + 1 for v in k)
    if size > 32_000_000:
        raise ValueError("Convolution exceeds the working memory budget")
    order = np.argsort(-k)
    k = np.ascontiguousarray(k[order], dtype=np.int32)
    a = np.ascontiguousarray(a[:, order], dtype=float)
    c = len(k)
    n = np.zeros(size, dtype=int)
    step = 1
    for v in k:
        if v:
            n += np.arange(size) // step % (v + 1)
            step *= int(v + 1)
    one = np.zeros(size)
    one[0] = 1
    h = np.empty((c, int(k.sum()) + 1))

    def mul(i, p):
        x, w = rule(a[i].sum(), int(k.sum()) // 2 + 1)
        out = np.empty_like(p)
        kernel()(c, k, a[i], len(x), x, w, size, p, out)
        return out

    # outside contains the product of every row except those in [lo, hi).
    # At a leaf, reversing its coefficients implements t -> K-t.
    def visit(lo, hi, outside):
        if hi - lo == 1:
            h[lo] = np.bincount(n, mul(lo, one) * outside[::-1], minlength=h.shape[1])
            return
        mid = (lo + hi) // 2
        for start, end, other in [(lo, mid, range(mid, hi)), (mid, hi, range(lo, mid))]:
            p = outside
            for i in other:
                p = mul(i, p)
            visit(start, end, p)

    visit(0, c, one)
    totals = h.sum(axis=1)
    np.testing.assert_allclose(totals, totals[0], rtol=1e-9, atol=0)
    return h / totals[:, None]
