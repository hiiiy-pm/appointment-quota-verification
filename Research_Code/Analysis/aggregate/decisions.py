"""Compare two uses of the same source against the same list."""

from pathlib import Path
from inputs import table_path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results"
O = D.parent / "output"
(O / "rows").mkdir(parents=True, exist_ok=True)
k = ["pop", "spec", "cv", "seed", "q"]
z = pd.read_csv(table_path(D / "main/comparisons.csv"))
l = pd.read_csv(table_path(D / "main/lists.csv")).set_index(k + ["source"])
p = pd.read_csv(table_path(D / "main/paired.csv")).set_index(["pop", "contrast", "metric"])
s = (
    z[z.change == "LW-L"]
    .merge(z[z.change == "W-L"], on=k, validate="1:1", suffixes=("_add", "_sub"))
    .sort_values(k)
)
rows = []
for _, t in s.iterrows():
    key = tuple(t[k])
    b = l.loc[key + ("L",)]
    r = dict(zip(k, key), seats=int(b.seats))
    for j, m in [("add", "LW"), ("sub", "W")]:
        x = l.loc[key + (m,)]
        n = int(x.hits - b.hits)
        v = t["turnover_" + j] * b.seats
        h = round(v)
        assert (
            x.seats == b.seats
            and abs(v - h) < 1e-7
            and abs(n) <= h <= b.seats
            and n == t["net_" + j]
        )
        assert x.lo - b.hi == t["min_net_" + j] and x.hi - b.lo == t["max_net_" + j]
        r.update(
            {
                j: n,
                j + "_changed": h,
                j + "_min": int(x.lo - b.hi),
                j + "_max": int(x.hi - b.lo),
            }
        )
    r["opposite"] = r["add"] * r["sub"] < 0
    r["opposite_under_ties"] = (
        r["add_min"] > 0 > r["sub_max"] or r["sub_min"] > 0 > r["add_max"]
    )
    rows.append(r)
a = pd.DataFrame(rows)
u = a.query("seed==0")
v = u.query("q==10 and opposite")
assert len(u) == 96 and len(a) == 336 and len(v) == 6 and u.opposite.sum() == 43
assert u.opposite.equals(u.opposite_under_ties)
assert len(u.query("add>0 and sub<0")) == 42
tex = []
for t in v.itertuples():
    parts = ["Full" if t.pop == "all" else "Retained", t.spec + "/" + t.cv]
    for m, n, h in [("LW", t.add, t.add_changed), ("W", t.sub, t.sub_changed)]:
        f = p.loc[t.pop, t.spec + "_" + t.cv + "_" + m + "-L", "recall10"]
        assert abs(f.point - n / (3003 if t.pop == "all" else 2306)) < 1e-10
        parts += [str(h), "$%+d$" % n, "$[%.2f, %.2f]$" % (100 * f.low, 100 * f.high)]
    tex.append(" & ".join(parts) + r" \\")
(O / "rows/decisions.tex").write_text("\n".join(tex) + "\n")


def swaps(x):
    return min(x.taken, x.tie_size - x.taken)


def allowance(t):
    key = tuple(t[k])
    return int(sum(swaps(l.loc[key + (j,)]) for j in ("L", "L", "W", "LW")))


a["gap"] = a.sub_changed - a.add_changed
a["lower_bound"] = a.gap - a.apply(allowance, axis=1)
a["gap_pp"] = 100 * a.gap / a.seats
a.to_csv(O / "decisions.csv", index=False)
assert (a.gap > 0).all() and (a.lower_bound > 0).sum() == 324
assert (a.query("seed==0").lower_bound > 0).sum() == 95
assert a.query("q==10").lower_bound.min() == 51
assert (v.apply(lambda r: min(abs(r["add"]), abs(r["sub"])), axis=1) >= 10).sum() == 0
for t in v.itertuples():
    for m in ("LW", "W"):
        f = p.loc[t.pop, t.spec + "_" + t.cv + "_" + m + "-L", "recall10"]
        assert f.low < 0 < f.high
