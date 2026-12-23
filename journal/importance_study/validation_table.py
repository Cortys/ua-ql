"""Rebuild Table 4 from the saved timings and posterior errors."""

import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).parent
with (root / "scale_validation.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
design = {(c, m) for c in (3, 4, 5, 6, 8, 10) for m in (25, 50, 100) if c <= 6 or m <= 50}
assert {(int(r["C"]), int(r["m"])) for r in rows} == design
assert len(rows) == 4800
lines = [
    r"\begin{tabular}{@{}rrrrrrrr@{}}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{MAE} & \multicolumn{2}{c}{ESS} & \multicolumn{2}{c@{}}{Speedup} \\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
    r"$C$ & $m$ & Uniform & Informed & Uniform & Informed & Uniform & Informed \\",
]
last = None
for c, m in sorted(design):
    if last != c:
        lines.append(r"\midrule" if last is None else r"\addlinespace[3pt]")
    cells = [str(c) if c != last else "", str(m)]
    last = c
    for metric in ["MAE", "ESS", "speedup"]:
        for method in ["uniform", "informed"]:
            group = [r for r in rows if (int(r["C"]), int(r["m"]), r["method"]) == (c, m, method)]
            assert len(group) == 150 and len({(r["case"], r["seed"]) for r in group}) == 150

            def avg(field, group=group):
                return mean(float(r[field]) for r in group)

            if metric == "MAE":
                cells.append(f"{avg(metric):.4f}")
            elif metric == "ESS":
                cells.append("$" + f"{avg(metric):,.0f}".replace(",", "{,}") + "$")
            else:
                ratio = avg("conv_ms") / avg("sample_ms")
                value = f"{ratio:.2f}" if ratio < 100 else f"{ratio:,.0f}".replace(",", "{,}")
                cells.append("$" + value + r"\times$")
    lines.append(" & ".join(cells) + r" \\")
lines.extend([r"\bottomrule", r"\end{tabular}"])
(root / "validation.tex").write_text("\n".join(lines) + "\n")
