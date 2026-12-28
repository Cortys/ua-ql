from types import SimpleNamespace

import numpy as np

from uaql.multiclass import benchmark, crossover, uci, validation


def test_cold_cache_design(tmp_path, monkeypatch):
    # Simulate the cache file created by QuaPy on first use.
    def fetch(name, standardize):
        assert not standardize
        path = tmp_path / "uci_multiclass" / f"{name}.pkl"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fixture")
        y = np.repeat(np.arange(4), 120)
        return SimpleNamespace(Xy=(np.eye(4)[y], y))

    monkeypatch.setattr(uci, "fetch_UCIMulticlassLabelledCollection", fetch)
    monkeypatch.setattr(uci, "get_quapy_home", lambda: tmp_path)
    meta, jobs = benchmark.design(("hcv", 0))
    assert meta["C"] == 4 and len(jobs) == 64
    assert sum(len(job[-1]) for job in jobs) == 64 * 25
    assert all(np.array_equal(job[-1], np.tile(job[4], (25, 1))) for job in jobs)


def test_study_grids():
    assert len(validation.validation_jobs()) == 480
    for extra, classes, first_rep in [(False, crossover.CS, 1), (True, crossover.CS[:4], 11)]:
        batches = list(crossover.batches(extra))
        assert [(c, m) for c, m, _ in batches] == [
            (c, m) for c in classes for m in sorted(crossover.MS + crossover.EXTRA[c])
        ]
        for c, m, jobs in batches:
            rows = list(jobs)
            assert len(rows) == 270
            assert rows[0] == (c, m, 70, 0, first_rep, 2048)
            assert rows[-1] == (c, m, 98, 8, first_rep + 9, 2048)
