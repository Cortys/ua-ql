from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from uaql.multiclass.uci import OUT, REAL, SEEDS, prefetch, run

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    prefetch(REAL)
    with ProcessPoolExecutor(4) as executor:
        list(executor.map(run, [(n, s) for n in REAL for s in SEEDS]))
    (OUT / "wall_seconds.txt").write_text(str(perf_counter() - t))
