from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from quapy.method.multiclass.quadrature import kernel

from uaql.multiclass.validation import cache, compute, root, validation_jobs

if __name__ == "__main__":
    cache.mkdir(parents=True, exist_ok=True)
    kernel()
    jobs = validation_jobs()
    parts = []
    with ProcessPoolExecutor(12) as pool:
        futures = [pool.submit(compute, j) for j in jobs]
        for f in as_completed(futures):
            part = f.result()
            parts.append(part)
            if len(parts) % 10 == 0 or len(parts) < 4:
                print(len(parts), part.states.iloc[0], part.conv_ms.iloc[0], flush=True)
    df = pd.concat(parts).sort_values(["C", "m", "case", "seed", "method"])
    assert len(df) == 4800 and df.ESS.between(1, 12000).all()
    df.to_csv(root / "scale_validation.csv", index=False)
