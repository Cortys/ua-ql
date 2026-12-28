import numpy as np
import pandas as pd

from uaql.multiclass.common import RNG
from uaql.multiclass.crossover import CS, EXTRA, HERE, MS


def aggregate(df):
    rows = []
    for c in CS:
        # Each bootstrap row is a vector of within-stratum multiplicities reused across m.
        n = 20 if c <= 5 else 10
        weights = RNG([876, c]).multinomial(n, np.full(n, 1 / n), size=(5000, 27)).reshape(5000, 27 * n) / (27 * n)
        for m in sorted(MS + EXTRA[c]):
            a = df[(df.C == c) & (df.m == m)].sort_values(["d", "s", "r"])
            assert len(a) == 27 * n and a.groupby(["d", "s"]).size().eq(n).all()
            fs, bcc = a.fs.mean(), a.bcc.mean()
            boot = weights @ a[["fs", "bcc", "kf", "kb"]].to_numpy()
            f, b, fs_kl, bcc_kl = boot.T
            gap = bcc - fs
            bad = (a.ess < 30) | (a.mc > 0.03)
            shift = abs(a.g1.mean() / a.b1.mean() - a.g2.mean() / a.b2.mean())
            worst = bad.groupby(a.d).mean().max()
            reliable = bad.mean() <= 0.05 and worst <= 0.1 and shift <= 0.01 and a.checkTV.mean() <= 0.02
            row = {
                "C": c,
                "m": m,
                "N": len(a),
                "FS_AE": 2 * fs / c,
                "BCC_AE": 2 * bcc / c,
                "gain": gap / bcc,
                "TVgap": gap,
                "FS_KLD": a.kf.mean(),
                "BCC_KLD": a.kb.mean(),
                "KLgap": a.kb.mean() - a.kf.mean(),
                "exact": sum(a.n == 0),
                "retried": sum(a.n == 8192),
                "ess50": a.ess.median(),
                "essMin": a.ess.min(),
                "mc": a.mc.mean(),
                "bad": bad.sum(),
                "worstRate": worst,
                "shift": shift,
                "checks": a.checkTV.count(),
                "checkTV": a.checkTV.mean(),
                "checkGap": a.checkGap.abs().mean(),
                "checkMinESS": a.checkESS.min(),
                "bound": (c - 1) / (m + c),
                "reliable": reliable,
            }
            for key, vals in [("gain", 1 - f / b), ("TVgap", b - f), ("KLgap", bcc_kl - fs_kl)]:
                row[key + "Lo"], row[key + "Hi"] = np.quantile(vals, [0.025, 0.975])
            rows.append(row)
    out = pd.DataFrame(rows)
    out["usable"] = out.groupby("C").reliable.cummin().astype(bool)
    return out


if __name__ == "__main__":
    cells = aggregate(pd.concat([pd.read_csv(HERE / f) for f in ["raw.csv", "extra.csv"]], ignore_index=True))
    cells.to_csv(HERE / "cells.csv", index=False, float_format="%.8g")
