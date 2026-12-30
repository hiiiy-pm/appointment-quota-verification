from pathlib import Path
from inputs import table_path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results"
p = D / "simultaneous"

b = pd.read_csv(table_path(p / "bands.csv"))
a = pd.read_csv(table_path(p / "adjacent.csv"))
k = ["pop", "spec", "cv"]
r = pd.read_csv(table_path(D / "rank_bands.csv")).query("seed==0").set_index(k + ["q"])
assert len(b) == 176 and len(a) == 80 and not b.isna().any().any() and not a.isna().any().any()
assert not b.duplicated(k + ["kind", "capacity"]).any() and not a.duplicated(k + ["q1"]).any()
for t in b.itertuples():
    u = r.loc[t.pop, t.spec, t.cv, t.capacity]
    assert t.lower_capacity == (0 if t.kind == "cumulative" else t.capacity - 5)
    assert t.net_cases == (
        u.cumulative_W_minus_L if t.kind == "cumulative" else u.band_W_minus_L
    )
    assert abs(t.recall_delta - t.net_cases / (3003 if t.pop == "all" else 2306)) < 1e-12
    assert abs(t.sim_low + t.sim_high - 2 * t.recall_delta) < 1e-12 and t.sim_low < t.sim_high
c = b.query('kind=="cumulative"').set_index(k + ["capacity"])
for t in a.itertuples():
    assert t.q2 == t.q1 + 5
    x, y = [c.loc[t.pop, t.spec, t.cv, q] for q in (t.q1, t.q2)]
    assert t.direction == int(x.net_cases < 0 < y.net_cases) - int(
        y.net_cases < 0 < x.net_cases
    )
    assert t.strict_L_to_W == (x.sim_high < 0 < y.sim_low)
    assert t.strict_W_to_L == (y.sim_high < 0 < x.sim_low)
    for f in (t.draw_share_L_to_W, t.draw_share_W_to_L):
        assert 0 <= f <= 1 and abs(5000 * f - round(5000 * f)) < 1e-8
assert not a[["strict_L_to_W", "strict_W_to_L"]].any().any()
assert a.direction.value_counts().to_dict() == {0: 68, -1: 7, 1: 5}
sig = b.sim_low * b.sim_high > 0
assert sig.sum() == 10 and (a.query("q1==5").direction != 0).sum() == 7
out = D.parent / "output/rows"
out.mkdir(parents=True, exist_ok=True)
lines = []
for t in b[sig | ((b["pop"] == "all") & (b.spec == "V10") & (b.capacity == 5))].itertuples():
    label = "Full" if t.pop == "all" else "Retained"
    q = (str(t.lower_capacity) + "--" if t.lower_capacity else "Top ") + str(t.capacity) + r"\%"
    lines.append(
        (
            "%s & %s/%s & %s & $%+d$ & $%+.2f$ & $[%.2f, %.2f]$"
            % (
                label,
                t.spec,
                t.cv,
                q,
                t.net_cases,
                100 * t.recall_delta,
                100 * t.sim_low,
                100 * t.sim_high,
            )
        )
        + r" \\"
    )
assert len(lines) == 12
(out / "sim.tex").write_text("\n".join(lines) + "\n")
