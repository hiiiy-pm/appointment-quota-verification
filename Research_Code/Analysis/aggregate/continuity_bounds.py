"""Bounds given unstratified within-setting pairwise case counts only."""

from pathlib import Path
from inputs import table_path
import csv

root = Path(__file__).resolve().parents[1] / "results"


def read(f):
    with table_path(root / f).open() as h:
        return list(csv.DictReader(h))


def key(r):
    return r["pop"], r["spec"], r["cv"]


m = {
    (key(r), r["source"]): int(r["hits"])
    for r in read("main/lists.csv")
    if r["seed"] == "0" and r["q"] == "10"
}
e = {key(r): int(r["events"]) for r in read("main/performance.csv") if r["seed"] == "0"}
pairs = {(key(r), r["comparison"]): r for r in read("direct/overlap.csv")}
out = []
for row in read("exclusive.csv"):
    k = key(row)
    l, x, y = [m[k, t] for t in ("L", "LW", "W")]

    def both(c, a, b):
        r = pairs[k, c]
        z = a - int(r["cases_out"])
        assert z == b - int(r["cases_in"])
        return z

    u, v, w = both("add", l, x), both("sub", l, y), both("combined_vs_wifi", y, x)
    assert w == int(row["shared_cases"])
    feasible = []
    for t in range(min(l, x, y) + 1):
        cells = [
            t,
            u - t,
            v - t,
            w - t,
            l - u - v + t,
            x - u - w + t,
            y - v - w + t,
            e[k] - l - x - y + u + v + w - t,
        ]
        if min(cells) < 0:
            continue
        assert sum(cells) == e[k]
        feasible.append(cells[4])
    low = max(0, u + v - l, u + w - x, v + w - y)
    high = min(u, v, w, e[k] - l - x - y + u + v + w)
    assert feasible and feasible == list(range(l - u - v + low, l - u - v + high + 1))
    a, b = feasible[0], feasible[-1]
    out.append([*k, e[k], l, x, y, u, v, w, a, b])
assert len(out) == 16 and out[3][-2:] == [76, 121]
d = root.parent / "output"
d.mkdir(exist_ok=True)
with (d / "continuity_bounds.csv").open("w", newline="") as f:
    z = csv.writer(f)
    z.writerow("pop spec cv events l x y u v w min_L_only max_L_only".split())
    z.writerows(out)
