"""Exploratory analysis of ranked bands."""

from pathlib import Path
from inputs import table_path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results"
out = D.parent / "output"
(out / "rows").mkdir(exist_ok=True, parents=True)
K = ["pop", "spec", "cv", "seed", "q"]
l = pd.read_csv(table_path(D / "main/lists.csv")).set_index(
    K + ["source"], verify_integrity=True
)
c = pd.read_csv(table_path(D / "main/comparisons.csv")).set_index(
    K + ["change"], verify_integrity=True
)
rows = []
for (pop, spec, cv, seed), g in l.groupby(level=K[:4]):
    prev = {"W": 0, "L": 0, "LW": 0}
    last = 0
    for q in range(5, 31, 5):
        k = pop, spec, cv, seed, q
        a, b, h = [l.loc[k + (z,)] for z in ("L", "W", "LW")]
        v = c.loc[k + ("W-L",)]
        u = c.loc[k + ("LW-L",)]
        assert a.seats == b.seats == h.seats and all(t.lo <= t.hits <= t.hi for t in (a, b, h))
        assert v.net == b.hits - a.hits and u.net == h.hits - a.hits
        assert v.min_net == b.lo - a.hi and v.max_net == b.hi - a.lo
        row = dict(zip(K, k))
        row.update(first=last + 1, last=a.seats, places=a.seats - last)
        for x, y in zip(prev, [b, a, h]):
            row[x] = y.hits - prev[x]
            assert 0 <= row[x] <= row["places"]
            prev[x] = y.hits
        last = a.seats
        row.update(
            band_W_minus_L=row["W"] - row["L"],
            cumulative_W_minus_L=int(v.net),
            tie_low=int(v.min_net),
            tie_high=int(v.max_net),
            add=int(u.net),
            joint_minus_W=int(h.hits - b.hits),
        )
        rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(out / "rank_bands.csv", index=False)
q = t.pivot(index=K[:4], columns="q", values="cumulative_W_minus_L")
assert len(q) == 56 and (q.reset_index().seed == 0).sum() == 16
