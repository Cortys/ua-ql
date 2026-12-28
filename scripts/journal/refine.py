from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import pandas as pd

from uaql.multiclass.common import MET, RNG
from uaql.multiclass.pooled import HERE
from uaql.multiclass.refine import refine

KEY = ["C", "d", "m"]
SCORES = [method + t for method in ["FS", "BCC"] for t in MET]


def aggregate(df):
    df = df.copy()
    df["ess"] = df[["ess0", "ess1"]].min(axis=1)
    groups = df.groupby(KEY + ["share"])
    comp = groups[SCORES].mean()
    for method in ["FS", "BCC"]:
        comp[method + "gap"] = abs(comp[method + "coverage"] - 0.95)
    diag = groups.agg(
        n=("rep", "size"),
        exact=("exact", "sum"),
        retries=("retry", "sum"),
        failed=("flag", "sum"),
        min_ess=("ess", "min"),
        max_mc=("mc", "max"),
        mean_mc=("mc", "mean"),
        mean_end_mc=("end_mc", "mean"),
        mean_tv=("tv", "mean"),
    )
    cells = comp.groupby(KEY).mean()
    for metric in ["AE", "KLD", "gap", "width"]:
        cells[metric] = cells["FS" + metric] - cells["BCC" + metric]
    totals = diag.groupby(KEY).agg(
        {
            "n": "sum",
            "exact": "sum",
            "retries": "sum",
            "failed": "sum",
            "min_ess": "min",
            "max_mc": "max",
            "mean_mc": "mean",
            "mean_end_mc": "mean",
            "mean_tv": "mean",
        }
    )
    return comp.join(diag).reset_index(), cells.join(totals).assign(flag=totals.failed > 0).reset_index()


def bootstrap(df):
    rng = RNG(213)
    rows = []
    for key, g in df.groupby(KEY):
        # Multinomial bootstrap frequencies within each fixed population.
        x = g.sort_values(["share", "rep"])[SCORES].values.reshape(9, 30, 8)
        f = rng.multinomial(30, np.full(30, 1 / 30), size=(9, 1000))
        v = f @ x / 30
        v[:, :, [2, 6]] = abs(v[:, :, [2, 6]] - 0.95)
        ci = np.quantile((v[:, :, :4] - v[:, :, 4:]).mean(0), [0.025, 0.975], axis=0)
        row = dict(zip(KEY, key))
        for i, metric in enumerate(["AE", "KLD", "gap", "width"]):
            row[metric + "_lo"], row[metric + "_hi"] = ci[:, i]
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.read_csv(HERE / "trials.csv.gz")
    assert len(df) == 39690 and df.flag.sum() == 289
    for n in map(int, sys.argv[1:]):
        cache = HERE / f"retry-{n}.csv"
        ids = df.index[df.flag]
        if not cache.exists():
            with ProcessPoolExecutor(1 if n > 16384000 else 10) as pool:
                for i, row in pool.map(refine, ((i, df.loc[i], n) for i in ids)):
                    df.loc[i] = row
            df.loc[ids].to_csv(cache)
        batch = pd.read_csv(cache, index_col=0)
        assert batch.index.equals(ids)
        df.loc[ids] = batch
        comp, cells = aggregate(df)
        print(n, df.flag.sum(), cells.flag.sum(), flush=True)
        if not df.flag.any():
            assert cells.n.eq(270).all() and len(cells) == 147
            assert (df.loc[~df.exact, ["ess0", "ess1"]] >= 20).all().all() and df.mc.max() <= 0.01
            cells = cells.merge(bootstrap(df), on=KEY, validate="one_to_one")
            for name, data in [("cells", cells), ("components", comp), ("retries", df[df.retry])]:
                data.to_csv(HERE / (name + ".csv"), index=False)
            print((cells[["AE", "KLD", "gap", "width"]] < 0).sum())
            break
