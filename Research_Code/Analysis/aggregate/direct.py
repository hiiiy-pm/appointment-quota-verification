from pathlib import Path
from inputs import table_path
import pandas as pd, numpy as np

D = Path(__file__).resolve().parents[1] / "results"
p = D / "direct"
out = D.parent / "output/rows"
out.mkdir(exist_ok=True, parents=True)

K = ["pop", "spec", "cv"]


def read(f, col, n):
    a = pd.read_csv(table_path(p / (f + ".csv")))
    assert len(a) == n and not a.isna().any().any()
    return a.set_index(K + [col], verify_integrity=True)


i = read("intervals", "metric", 96)
o = read("overlap", "comparison", 48)
t = read("second_round", "second_source", 48)
l = (
    pd.read_csv(table_path(D / "main/lists.csv"))
    .query("seed==0")
    .set_index(K + ["source", "q"])
)
a = pd.read_csv(table_path(D / "decisions.csv")).query("seed==0 and q==10").set_index(K)
assert len(a) == 16
direct = []
for pop in ["all", "refit"]:
    for sp in ("V10", "T10", "V26", "T26"):
        for cv in ("G", "S"):
            key = pop, sp, cv
            N = 3003 if pop == "all" else 2306
            b, w, j = [l.loc[key + (s, 10)] for s in ["L", "W", "LW"]]
            h = l.loc[key + ("L", 5)]
            k = b.seats
            u, v, x = [o.loc[key + (c,)] for c in ("add", "sub", "combined_vs_wifi")]
            for f, g, m in [(u, j, b), (v, w, b), (x, j, w)]:
                assert f.k == k == f.common + f.changed and 0 < f.changed <= k
                assert 0 <= g.hits - f.cases_in == m.hits - f.cases_out <= f.common
                assert np.allclose(
                    [f.rate_in, f.rate_out],
                    [f.cases_in / f.changed, f.cases_out / f.changed],
                    atol=1e-12,
                    rtol=0,
                )
                assert (
                    0
                    <= min(f.cases_in, f.cases_out)
                    <= max(f.cases_in, f.cases_out)
                    <= f.changed
                )
            assert (u.changed, v.changed) == (a.loc[key].add_changed, a.loc[key].sub_changed)
            assert abs(v.changed - u.changed) <= x.changed <= v.changed + u.changed
            z = dict(
                sub_minus_add_turnover=(v.changed - u.changed) / k,
                direct_change_share=x.changed / k,
                combined_minus_wifi_recall=(j.hits - w.hits) / N,
                add_minus_sub_exchange=u.rate_in - u.rate_out - v.rate_in + v.rate_out,
                add_recall=(j.hits - b.hits) / N,
                sub_recall=(w.hits - b.hits) / N,
            )
            for m, value in z.items():
                r = i.loc[key + (m,)]
                assert (
                    abs(value - r.estimate) < 1e-12
                    and r.low <= r.high
                    and r.sim_low < value < r.sim_high
                    and abs(r.sim_high + r.sim_low - 2 * value) < 1e-12
                )
            f, g, m = [t.loc[key + (s,)] for s in ("L", "W", "LW")]
            assert f.next_cases == b.hits - h.hits
            for q in [f, g, m]:
                assert (
                    q.first_seats == h.seats
                    and q.next_seats == k - h.seats
                    and q.first_cases == h.hits
                    and 0 <= q.next_cases <= q.next_seats
                )
                assert q.next_cases - f.next_cases == q.net_vs_continuing_L
            group = ["Full" if pop == "all" else "Retained", sp + "/" + cv]

            def row(values):
                return " & ".join(group + list(map(str, values))) + r" \\"

            def ci(name):
                y = i.loc[key + (name,)]
                return r"$%.2f\,[%.2f,%.2f]$" % (
                    100 * y.estimate,
                    100 * y.sim_low,
                    100 * y.sim_high,
                )

            direct.append(row([ci(n) for n in list(z)[:4]]))
    if pop == "all":
        direct.append(r"\midrule")
(out / "direct_intervals.tex").write_text("\n".join(direct) + "\n")
