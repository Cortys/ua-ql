"""Run from the checkout with .venv/bin/python -B journal_binary_audit/audit.py."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
RESULTS = ROOT / "results/small_sample"
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_paper_artifacts as paper

labels = {
    "acc": "ACC",
    "discrete_acc": "Rounded ACC",
    "bayesian_cc": "BCC",
    "mean_finite_sample_pushdown_acc": "FS-UP-ACC",
}
files = sorted(p for p in (RESULTS / "raw").glob("*/*/*.parquet") if p.parent.name in labels)
assert len(files) == 29 * 3 * len(labels)
versions = set()
for path in files:
    meta = json.loads(path.with_suffix(".metadata.json").read_text())
    cfg = meta["resolved_config"]["methods"]
    assert meta["result_method"] == path.parent.name
    assert meta["app_seed"] == 0 and meta["split_seed"] in range(3)
    assert cfg["acc"]["norm"] == "clip"
    if meta["result_method"] == "discrete_acc":
        assert cfg["discrete_acc"]["discretize"]
    if meta["result_method"] == "bayesian_cc":
        assert cfg["bayesian_cc"]["posterior_seed"] == 0
    if meta["result_method"] == "mean_finite_sample_pushdown_acc":
        assert cfg["pushdown_acc"]["posterior_seed"] == 0
        assert cfg[meta["result_method"]]["summary"] == "mean"
    versions.add((meta["result_method"], meta["git"]["repo"], meta["git"]["quapy"]))
print("Recorded revisions", sorted(versions))
raw = pd.read_parquet([str(p) for p in files])
assert raw.sample_size.eq(25).all() and set(raw.app_seed) == {0}
keys = ["dataset", "split_seed", "app_seed", "sample_id", "true_prevalence", "status"]
q = raw.pivot(index=keys, columns="method", values="predicted_prevalence").sort_index()
assert q.shape == (56550, 4) and ((q >= 0) & (q <= 1)).all().all()
counts = q.groupby(level=["dataset", "split_seed", "true_prevalence"]).size()
assert len(counts) == 29 * 3 * 26 and counts.eq(25).all()
print(q.index.get_level_values("status").value_counts())
x = 25 * q.acc.clip(0, 1)
rounded = np.floor(x + 0.5) / 25
print("half ties", (x % 1 == 0.5).sum(), "minimum half distance", abs(x % 1 - 0.5).min())
assert np.array_equal(rounded, q.discrete_acc)
q["discrete_acc"] = rounded
truth = q.index.get_level_values("true_prevalence").to_numpy()[:, None]
p = np.clip(truth, 1e-12, 1 - 1e-12)
v = q.clip(1e-12, 1 - 1e-12).to_numpy()
losses = {"AE": abs(q.to_numpy() - truth), "KLD": p * np.log(p / v) + (1 - p) * np.log((1 - p) / (1 - v))}
agg = paper._read_per_dataset(RESULTS)
summary = {}
rows = []
for metric, values in losses.items():
    loss = pd.DataFrame(values, index=q.index, columns=q.columns)
    saved = raw.pivot(index=keys, columns="method", values=metric).loc[q.index, q.columns]
    means = loss.groupby(level="dataset").mean()[list(labels)]
    reference = agg.pivot(index="dataset", columns="method", values=metric)[list(labels)]
    for name, a, b in [("raw", loss, saved), ("aggregate", means, reference)]:
        print(metric, name, "max error", abs(a - b).max().max())
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
    summary[metric] = means
    for method, label in labels.items():
        delta = means.discrete_acc - means[method]
        rows.append(
            {
                "metric": metric,
                "method": label,
                "macro": means[method].mean(),
                "rounded_minus_method": delta.mean(),
                "median_difference": delta.median(),
                "lower": (delta < -1e-12).sum(),
                "tied": (abs(delta) <= 1e-12).sum(),
                "higher": (delta > 1e-12).sum(),
            }
        )
        if method != "discrete_acc":
            means["rounded_minus_" + method] = delta
pd.concat(summary, axis=1).to_csv(OUT / "datasets.csv")
stats = pd.DataFrame(rows).set_index(["method", "metric"])
stats.to_csv(OUT / "summary.csv")
print(stats.to_string())
boundary = (q == 0) | (q == 1)
print("Boundary predictions", boundary.sum(), "incorrect", (boundary & (q != truth)).sum())
for metric, values in losses.items():
    gap = pd.DataFrame(values, columns=q.columns)
    for method in ["acc", "discrete_acc"]:
        diff = gap[method] - gap["mean_finite_sample_pushdown_acc"]
        endpoint = boundary[method].to_numpy()
        print(
            metric,
            method,
            "gap vs FS-UP-ACC, endpoint/interior contributions",
            diff[endpoint].sum() / len(diff),
            diff[~endpoint].sum() / len(diff),
        )
tex = [
    r"\begin{table}[t]",
    r"\centering",
    r"\caption{Binary APP results for $m=25$. AE and KLD are macro averages over 29 datasets (lower is better). L/E/H counts datasets where rounded ACC has lower, equal, or higher mean loss than the row method.}",
    r"\label{tab:binary-rounded-acc}",
    r"\small",
    r"\begin{tabular}{lrrrr}",
    r"\toprule",
    r"Method & AE & L/E/H & KLD & L/E/H \\",
    r"\midrule",
]
for method in labels.values():
    cells = [method]
    for metric in losses:
        s = stats.loc[(method, metric)]
        score = f"{s.macro:.5f}"
        if s.macro == stats.xs(metric, level="metric").macro.min():
            score = r"\textbf{" + score + "}"
        cells.extend([score, "---" if method == "Rounded ACC" else f"{s.lower:.0f}/{s.tied:.0f}/{s.higher:.0f}"])
    tex.append(" & ".join(cells) + r" \\")
(OUT / "binary.tex").write_text("\n".join(tex + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))
