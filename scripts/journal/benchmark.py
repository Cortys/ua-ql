"""Finite-target multiclass benchmark. Four or more classes."""

from concurrent.futures import ProcessPoolExecutor
import os


def run():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

    import pandas as pd

    from uaql.multiclass.benchmark import DATA, OUT, design, evaluate
    from uaql.multiclass.common import RNG
    from uaql.multiclass.uci import SEEDS, prefetch

    OUT.mkdir(parents=True, exist_ok=True)
    prefetch(DATA)
    with ProcessPoolExecutor(12) as pool:
        designs = list(pool.map(design, [(name, s) for name in DATA for s in SEEDS]))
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
