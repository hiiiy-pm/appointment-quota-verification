"""Derive entrants and conservative tie bounds."""

from pathlib import Path
from inputs import table_path
import csv
from fractions import Fraction as F

root = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with table_path(root / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["pop"], r["spec"], r["cv"]


def index(rows, field):
    result = {(key(r), r[field]): r for r in rows}
    assert len(result) == len(rows) == 48
    return result


L = index([r for r in read("main/lists.csv") if r["q"] == "10" and r["seed"] == "0"], "source")
P = index(read("direct/overlap.csv"), "comparison")
rows = []
tex = []
for c in read("cells.csv"):
    k = key(c)

    def rad(z):
        r = L[k, z]
        t = int(r["taken"])
        return min(t, int(r["tie_size"]) - t)

    a, b, w = map(rad, ["L", "LW", "W"])

    def compare(kind, source, tie, field, exitfield):
        r = P[k, kind]
        m = int(r["changed"])
        h = int(r["cases_in"])
        o = int(r["cases_out"])
        assert h == int(c["LW_W_only"]) + int(c[field]) and o == int(c["L_only"]) + int(
            c[exitfield]
        )
        assert h - o == int(L[k, source]["hits"]) - int(L[k, "L"]["hits"]) and h <= m and o <= m
        assert 0 <= tie < m
        return m, h, o, F(h, m), F(max(0, h - tie), m + tie), min(F(1), F(h + tie, m - tie))

    M, H, O, R, lo, hi = compare("add", "LW", a + b, "LW_only", "L_W_only")
    m, h, o, r, low, high = compare("sub", "W", a + w, "W_only", "L_LW_only")
    B = 2 * a + b + w
    assert o - O > B and h - H > B and int(c["L_only"]) > a + b + w
    rows.append(
        [
            *k,
            M,
            H,
            m,
            h,
            float(100 * (R - r)),
            float(100 * (lo - high)),
            float(100 * (hi - low)),
            a,
            b,
            w,
            o - O - B,
            h - H - B,
            int(c["L_only"]) - a - b - w,
        ]
    )

    def signed(v):
        return "$" + format(v, "+d") + "$" if v else "0"

    if len(tex) == 8:
        tex.append(r"\midrule")
    tex.append(
        " & ".join(
            map(
                str,
                [
                    "Full" if k[0] == "all" else "Retained",
                    k[1] + "/" + k[2],
                    L[k, "L"]["hits"],
                    f"{H}/{M}",
                    f"{float(100*R):.1f}",
                    signed(H - O),
                    f"{h}/{m}",
                    f"{float(100*r):.1f}",
                    signed(h - o),
                    P[k, "combined_vs_wifi"]["changed"],
                ],
            )
        )
        + r"\\"
    )
assert len(rows) == len(set(tuple(r[:3]) for r in rows)) == 16
d = root.parent / "output"
d.mkdir(exist_ok=True)
with (d / "entrants.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        "pop spec cv LW_entrants LW_cases W_entrants W_cases rate_gap_pp lower_pp upper_pp rL rLW rW retained_gap_lower new_gap_lower L_only_lower".split()
    )
    writer.writerows(rows)
(d / "rows").mkdir(parents=True, exist_ok=True)
(d / "rows/entrants.tex").write_text("\n".join(tex) + "\n")
