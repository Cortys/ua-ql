"""Check paired samples and summarize the three-class datasets."""

import json

import numpy as np
import pandas as pd
from quapy.method.multiclass import grid

from uaql.multiclass.uci import OUT, REAL, REPEATS, SEEDS, SIZE

methods = ["CC", "ACC", "Cast", "FS", "BCC"]
rows = []
for name in REAL:
    c, m, r = 3, SIZE, REPEATS
    for seed in SEEDS:
        stem = OUT / f"{name}_{seed}"
        meta = json.loads(stem.with_suffix(".json").read_text())
        frame = pd.read_parquet(stem.with_suffix(".parquet"))

        def matrix(prefix, frame=frame, c=c):
            return frame[[prefix + str(i) for i in range(c)]].to_numpy()

        J, K = matrix("J"), matrix("K")
        np.testing.assert_array_equal(J, np.repeat(grid(m, c), r, axis=0))
        assert np.all(K.sum(1) == m) and len(np.unique(K, axis=0)) == meta["unique"]
        for method in methods:
            P = matrix(method + "_p")
            assert P.min() >= 0 and np.allclose(P.sum(1), 1)
            assert np.allclose(abs(P - J / m).mean(1), frame[method + "_AE"])
            assert np.isfinite(frame[method + "_KLD"]).all()
            row = {
                "dataset": name,
                "seed": seed,
                "method": method,
                "samples": len(J),
                "unique": meta["unique"],
                "tables": meta["tables"],
                "seconds": meta["times"][method],
            }
            for metric in ["AE", "KLD"]:
                v = frame[method + "_" + metric]
                row[metric] = v.mean()
                row["delta_" + metric] = (v - frame["FS_" + metric]).mean()
            if method in ("FS", "BCC"):
                low, h = matrix(method + "_lo"), matrix(method + "_hi")
                assert np.all((0 <= low) & (low <= h) & (h <= 1))
                row.update(coverage=((low <= J / m) & (J / m <= h)).mean(), width=(h - low).mean())
            a, b = (J + 0.5) / (m + 0.5 * c), (P * m + 0.5) / (m + 0.5 * c)
            row["KLD_half"] = (a * np.log(a / b)).sum(1).mean()
            rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(OUT / "splits.csv", index=False)
avg = df.drop(columns="seed").groupby(["dataset", "method"], sort=False).mean()
macro = avg.loc[REAL].groupby("method").mean()
for method in methods:
    avg.loc[("Macro", method), :] = macro.loc[method]
avg.to_csv(OUT / "summary.csv")
print(macro.to_string())
print(avg.AE.unstack().to_string())
print(avg.KLD.unstack().to_string())
