from pathlib import Path
from inputs import table_path
import csv

p = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    return list(csv.DictReader(table_path(p / (name + ".csv")).open()))


def key(r):
    return r["spec"], r["cv"], r["mode"], r["policy"]


m = {(key(r), r["source"]): r for r in rows("sensitivity/metrics")}
c = {(key(r), r["contrast"]): r for r in rows("sensitivity/contrasts")}
assert len(m) == len(c) == 36


def ref(name):
    return {
        (r["spec"], r["cv"], r["source"]): r
        for r in rows("main/" + name)
        if r["pop"] == "all" and r["seed"] == "0" and r.get("q", "10") == "10"
    }


a, b = ref("performance"), ref("lists")
n = 0
for (k, t), r in m.items():
    assert int(r["lo"]) <= int(r["hits"]) <= int(r["hi"])
    assert r["pooled_auc"] == m[k[:3] + ("pooled",), t]["pooled_auc"]
    if k[2:] == ("original", "pooled"):
        idx = (*k[:2], t)
        assert (
            abs(float(a[idx]["auc"]) - float(r["pooled_auc"])) <= 1e-8
            and b[idx]["hits"] == r["hits"]
        )
        n += 1
assert n == 12
tex = []
for (k, t), r in c.items():
    u, v = t.split("-")
    x, y = int(r["first_only_cases"]), int(r["second_only_cases"])
    assert int(m[k, u]["hits"]) - x == int(m[k, v]["hits"]) - y
    assert x - y == int(r["net"]) and x + y == int(r["exclusive_cases"])
    assert int(r["shared"]) + int(r["each_only"]) == 2027 and max(x, y) <= int(r["each_only"])
    if t == "LW-W":
        hits = [int(m[k, z]["hits"]) for z in ["L", "W", "LW"]]
        tex.append(
            " & ".join(
                map(
                    str,
                    [
                        k[0] + "/" + k[1],
                        "All" if k[2] == "original" else "Reduced",
                        "Pool" if k[3] == "pooled" else "Fold",
                        *hits,
                        hits[2] - hits[0],
                        x,
                        y,
                        x - y,
                        x + y,
                    ],
                )
            )
            + r"\\"
        )

rows_dir = p.parent / "output/rows"
rows_dir.mkdir(parents=True, exist_ok=True)
(rows_dir / "sensitivity.tex").write_text("\n".join(tex) + "\n")


reduced_rows = []
for spec, cv in (("V10", "G"), ("T10", "S")):
    for source in ("L", "LW"):
        baseline, reduced = [
            m[(spec, cv, mode, "pooled"), source] for mode in ("original", "omit_coverage")
        ]
        places = int(reduced["seats"])
        changed = int(reduced["changed_places"])
        assert 0 <= changed <= places == int(baseline["seats"])
        delta = int(reduced["hits"]) - int(baseline["hits"])
        values = [spec + "/" + cv if source == "L" else "", source]
        values.extend(
            format(float(row["pooled_auc"]), ".5f").removeprefix("0")
            for row in (baseline, reduced)
        )
        values.extend(
            [str(changed), f"{100*changed/places:.2f}" + r"\%", "$" + format(delta, "+d") + "$"]
        )
        reduced_rows.append(" & ".join(values).lstrip() + r"\\")
(rows_dir / "coverage_change.tex").write_text("\n".join(reduced_rows) + "\n", encoding="utf-8")
