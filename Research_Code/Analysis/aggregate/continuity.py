"""Three-list allocation and turnover under a common ranking."""

from pathlib import Path
from inputs import table_path
from plots import save_figure
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

p = Path(__file__).resolve().parents[1] / "results"
d = p.parent / "output"
d.mkdir(exist_ok=True)


def rows(f):
    with table_path(p / f).open() as h:
        return list(csv.DictReader(h))


def key(r):
    return (r["pop"], r["spec"], r["cv"])


R = rows("three/continuity.csv")
obs = {key(r): r for r in R}
bounds = rows("continuity_bounds.csv")
assert len(R) == len(obs) == len(bounds) == 16 and len(set(map(key, bounds))) == 16
out = []
tex = []
for r in bounds:
    k = key(r)
    z = obs[k]
    assert all(z[i] == r[i] for i in "lxyuvw")
    l, x, y, u, v, w, t, q = map(int, [z[i] for i in [*"lxyuvw", "triple", "L_only"]])
    n = int(r["events"])
    lo = int(r["min_L_only"])
    hi = int(r["max_L_only"])
    a = [
        t,
        u - t,
        v - t,
        l - u - v + t,
        w - t,
        x - u - w + t,
        y - v - w + t,
        n - l - x - y + u + v + w - t,
    ]
    assert min(a) >= 0 and sum(a) == n and lo <= a[3] == q <= hi and sum(a[:4]) == l
    assert [a[0] + a[1] + a[4] + a[5], a[0] + a[2] + a[4] + a[6], a[0] + a[4]] == [x, y, w]
    if k == ("all", "T10", "S"):
        example = a
    out.append([*k, *a])
    tex.append(
        " & ".join(
            map(
                str,
                [
                    "Full" if k[0] == "all" else "Retained",
                    k[1] + "/" + k[2],
                    l,
                    t,
                    l - u,
                    l - v,
                    lo,
                    hi,
                    q,
                    f"{100*q/l:.1f}",
                ],
            )
        )
        + r"\\"
    )
with (d / "cells.csv").open("w", newline="") as h:
    c = csv.writer(h)
    c.writerow(
        "pop spec cv all_three L_LW_only L_W_only L_only LW_W_only LW_only W_only none".split()
    )
    c.writerows(out)
(d / "rows").mkdir(parents=True, exist_ok=True)
(d / "rows/continuity.tex").write_text("\n".join(tex) + "\n")
policy = next(r for r in rows("turnover/policies.csv")
              if key(r) == ("all", "T10", "S") and r["seed"] == "0" and r["rule"] == "as_ranked")
pairs = {r["comparison"]: r for r in rows("direct/overlap.csv") if key(r) == key(policy)}
size = int(policy["seats"])
lost = int(policy["jointly_omitted_students"])
a, b = [int(policy[s + "_changed"]) for s in ("LW", "W")]
shared = int(pairs["combined_vs_wifi"]["common"])
total = int(next(r["n"] for r in rows("main/performance.csv") if key(r) == key(policy)))
inside = [size-a-b+lost, b-lost, a-lost, lost]
both_new = shared-inside[0]
people = inside + [both_new, a-both_new, b-both_new, total-size-a-b+both_new]
assert sum(people) == total and all(0 <= x <= n for x, n in zip(example, people))
assert sum(people[i] for i in [0, 1, 4, 5]) == size == sum(people[i] for i in [0, 2, 4, 6])
with (d / "Figure_1.csv").open("w", newline="") as h:
    w = csv.writer(h)
    w.writerow(["original", "proposals", "students", "cases"])
    for i, (n, count) in enumerate(zip(people, example)):
        w.writerow(["L" if i < 4 else "Outside L", ("Both","LW only","W only","Neither")[i%4], n, count])

retained = [r[4] - r[5] for r in out]
new = [r[9] - r[8] for r in out]
assert (min(retained), max(retained), min(new), max(new)) == (19, 113, 4, 39)
for row, delta, gain in zip(out, retained, new):
    r = obs[tuple(row[:3])]
    assert delta - gain == int(r["x"]) - int(r["y"])
