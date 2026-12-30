"""Exact feasible counts given only cohort totals, list sizes, overlap and yields."""

from pathlib import Path
from inputs import table_path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results"
keys = ["pop", "spec", "cv"]
L = (
    pd.read_csv(table_path(D / "main/lists.csv"))
    .query("seed==0 and q==10")
    .set_index(keys + ["source"])
)
F = (
    pd.read_csv(table_path(D / "main/performance.csv"))
    .query("seed==0 and source=='LW'")
    .set_index(keys)
)
O = (
    pd.read_csv(table_path(D / "direct/overlap.csv"))
    .query("comparison=='combined_vs_wifi'")
    .set_index(keys)
)
R = []
for row in pd.read_csv(table_path(D / "exclusive.csv")).to_dict("records"):
    k = tuple(row[x] for x in keys)
    n, e = map(int, F.loc[k, ["n", "events"]])
    x, y = [int(L.loc[k + (s,), "hits"]) for s in ("LW", "W")]
    h, m = map(int, O.loc[k, ["common", "changed"]])
    outside = n - h - 2 * m
    lo = max(0, x - m, y - m, x + y - e)
    hi = min(h, x, y, outside + x + y - e)
    # Each integer s in [lo, hi] specifies case counts in four disjoint cells.
    vals = []
    for s in range(h + 1):
        if 0 <= x - s <= m and 0 <= y - s <= m and 0 <= e - x - y + s <= outside:
            vals.append(x + y - 2 * s)
    assert vals == list(range(x + y - 2 * lo, x + y - 2 * hi - 1, -2))
    assert (
        row["either_exclusive_cases"] in vals
        and x + y - 2 * row["shared_cases"] == row["either_exclusive_cases"]
    )
    R.append(
        dict(
            zip(keys, k),
            combined=x,
            wifi=y,
            shared_names=h,
            per_side=m,
            minimum=min(vals),
            maximum=max(vals),
            observed=row["either_exclusive_cases"],
        )
    )
out = pd.DataFrame(R)
assert len(out) == 16 and out.query("pop=='all' and spec=='T10' and cv=='S'")[
    ["minimum", "maximum", "observed"]
].values.tolist() == [[0, 484, 150]]
(D.parent / "output").mkdir(exist_ok=True)
out.to_csv(D.parent / "output/bounds.csv", index=False, lineterminator="\n")
