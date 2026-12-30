from pathlib import Path
from inputs import table_path
import pandas as pd
from fractions import Fraction

d = Path(__file__).resolve().parents[1] / "results"
a = pd.read_csv(table_path(d / "decisions.csv"))
l = pd.read_csv(table_path(d / "main/lists.csv")).set_index(
    ["pop", "spec", "cv", "seed", "q", "source"]
)
rows = []
for _, x in a.iterrows():
    k = tuple(x[["pop", "spec", "cv", "seed", "q"]])
    b = l.loc[k + ("L",)]

    def uncertainty(y):
        return int(min(y.taken, y.tie_size - y.taken))

    row = dict(zip(["pop", "spec", "cv", "seed", "q"], k))
    for n, t in [("add", "LW"), ("sub", "W")]:
        y = l.loc[k + (t,)]
        m = int(x[n + "_changed"])
        u = uncertainty(b) + uncertainty(y)
        assert int(x[n]) == y.hits - b.hits and m > 0
        row[n] = 100 * int(x[n]) / m
        if m > u:
            bounds = [
                Fraction(int(h), int(r))
                for h in [y.lo - b.hi, y.hi - b.lo]
                for r in [m - u, m + u]
            ]
            row[n + "_low"] = float(100 * min(bounds))
            row[n + "_high"] = float(100 * max(bounds))
        else:
            row[n + "_low"], row[n + "_high"] = -100.0, 100.0
    row["gap"] = row["add"] - row["sub"]
    row["lower"] = row["add_low"] - row["sub_high"]
    rows.append(row)
r = pd.DataFrame(rows)
out = d.parent / "output"
(out / "rows").mkdir(parents=True, exist_ok=True)
r.to_csv(out / "exchange.csv", index=False)
assert len(r) == 336 and r.query("q==10").gap.min() > 0
lines = []
for t in r.query("q==10 and seed==0").itertuples():
    lines.append(
        r"%s & %s/%s & $%+.2f$ & $%+.2f$ & $%+.2f$ & $%+.2f$ \\"
        % ("Full" if t.pop == "all" else "Retained", t.spec, t.cv, t.add, t.sub, t.gap, t.lower)
    )
(out / "rows/exchange.tex").write_text("\n".join(lines) + "\n")
