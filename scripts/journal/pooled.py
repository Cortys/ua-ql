from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import pandas as pd

from uaql.multiclass.pooled import HERE, SHARES, C, D, M, component

if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for m in M:
            for group in pool.map(component, product(C, D, [m], SHARES)):
                rows.extend(group)
            print(m, len(rows), round(perf_counter() - start, 1), sum(r["flag"] for r in rows), flush=True)
    pd.DataFrame(rows).to_csv(HERE / "trials.csv.gz", index=False, float_format="%.12g")
    (HERE / "seconds.txt").write_text(f"{perf_counter() - start:.2f}\n")
