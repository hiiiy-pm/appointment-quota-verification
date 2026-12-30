"""Feasible and observed disagreement counts for Table D.13."""

import csv
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "results"


def read(f):
    with f.open() as h:
        return list(csv.DictReader(h))


rows = read(p.parent / "output/bounds.csv")
assert rows == read(p / "bounds.csv") and len(rows) == 16
out = []
for r in rows:
    lo, hi, d, x, y = [
        int(r[k]) for k in ["minimum", "maximum", "observed", "combined", "wifi"]
    ]
    assert lo == abs(x - y) and lo < d < hi and (d - lo) % 2 == 0 and (hi - lo) % 2 == 0
    count = (hi - lo) // 2 + 1
    out.append(
        " & ".join(
            map(
                str,
                [
                    "Full" if r["pop"] == "all" else "Retained",
                    r["spec"] + "/" + r["cv"],
                    x,
                    y,
                    r["shared_names"],
                    lo,
                    hi,
                    count,
                    d,
                ],
            )
        )
        + r"\\"
    )
(p.parent / "output/rows").mkdir(parents=True, exist_ok=True)
(p.parent / "output/rows/disagreement.tex").write_text("\n".join(out) + "\n")
