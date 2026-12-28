from concurrent.futures import ProcessPoolExecutor
import sys
from time import perf_counter

import pandas as pd

from uaql.multiclass.crossover import HERE, batches, one


def run(extra):
    HERE.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(2) as pool, (HERE / ("extra.csv" if extra else "raw.csv")).open("w") as f:
        header = True
        for c, m, jobs in batches(extra):
            df = pd.DataFrame(pool.map(one, jobs, chunksize=3))
            df.to_csv(f, index=False, header=header, float_format="%.12g")
            f.flush()
            header = False
            print(
                c,
                m,
                round(100 * (1 - df.fs.mean() / df.bcc.mean()), 2),
                sum(df.ess < 30),
                round(df.mc.mean(), 4),
                round(perf_counter() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    run("extra" in sys.argv)
