"""Single-round and staged allocation relative to the same baseline list L."""

import csv
from pathlib import Path
from inputs import table_path

base = Path(__file__).resolve().parents[1] / "results"


def read(path):
    with table_path(base / path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["pop"], r["spec"], r["cv"]


def sign(i):
    return (i > 0) - (i < 0)


L = {
    (key(r), r["source"]): int(r["hits"])
    for r in read("main/lists.csv")
    if r["seed"] == "0" and r["q"] == "10"
}
S = {(key(r), r["second_source"]): r for r in read("direct/second_round.csv")}
assert len(L) == len(S) == 48
rows = []
tex = []
for k in dict.fromkeys(t for t, j in S):
    a = []
    b = []
    for j in ["L", "W", "LW"]:
        r = S[k, j]
        u = S[k, "L"]
        assert r["first_cases"] == u["first_cases"] and r["next_seats"] == u["next_seats"]
        assert int(u["first_cases"]) + int(u["next_cases"]) == L[k, "L"]
        a.append(L[k, j] - L[k, "L"])
        b.append(int(r["next_cases"]) - int(u["next_cases"]))
        assert b[-1] == int(r["net_vs_continuing_L"]) and sign(a[-1]) == sign(b[-1])
    assert a[2] >= a[1] and b[2] > b[1]
    data = [a[1], b[1], b[1] - a[1], a[2], b[2], b[2] - a[2]]
    rows.append([*k, *data])
    if len(tex) == 8:
        tex.append(r"\midrule")
    tex.append(
        " & ".join(
            map(
                str,
                [
                    "Full" if k[0] == "all" else "Retained",
                    k[1] + "/" + k[2],
                    u["first_cases"],
                    *[S[k, j]["next_cases"] for j in ["L", "W", "LW"]],
                    *[f"${x:+d}$" if x else "0" for x in data],
                ],
            )
        )
        + r"\\"
    )
assert len(rows) == 16
d = base.parent / "output"
d.mkdir(exist_ok=True)
with (d / "staged.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "pop spec cv W_once W_staged W_difference LW_once LW_staged LW_difference".split()
    )
    w.writerows(rows)
(d / "rows").mkdir(parents=True, exist_ok=True)
(d / "rows/staged.tex").write_text("\n".join(tex) + "\n")
