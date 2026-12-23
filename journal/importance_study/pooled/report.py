import numpy as np
import pandas as pd

from .run import MET, RNG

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
