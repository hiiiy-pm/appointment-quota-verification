"""Figure C.1. Check all three replacement budgets and plot W minus LW for entering cases."""

from pathlib import Path
from inputs import table_path
import csv
from plots import save_figure
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1] / "results"
output = root.parent / "output"
output.mkdir(exist_ok=True)


def read(name):
    with table_path(root / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def k(r):
    return r["pop"], r["spec"], r["cv"]

ref = {
    (k(r), r["source"]): int(r["hits"])
    for r in read("main/lists.csv")
    if r["q"] == "10" and r["seed"] == "0"
}
base = {(k(r), r["comparison"]): r for r in read("direct/overlap.csv")}
cells = {k(r): r for r in read("cells.csv")}
data = read("turnover/matched.csv")
assert len(data) == len({(k(r), r["pct"]) for r in data}) == 48
entrants = {k(r): r for r in read("entrants.csv")}
out = []
for key in cells:
    a, b = [base[key, t] for t in ["add", "sub"]]
    M, N = int(a["changed"]), int(b["changed"])
    assert M < N
    prev = None
    for pct in (50, 75, 100):
        (r,) = [r for r in data if k(r) == key and int(r["pct"]) == pct]
        x = {n: int(v) for n, v in r.items() if n not in ("pop", "spec", "cv")}
        m = x["replacements"]
        K = x["seats"]
        assert m == M * pct // 100 and K == int(a["k"]) == int(b["k"])
        L = x["L_hits"]
        assert L == ref[key, "L"]
        for t in ("W", "LW"):
            i, o, h, z, g = [x[t + "_" + j] for j in ["in", "out", "hits", "retained", "net"]]
            assert (
                0 <= i <= m
                and 0 <= o <= m
                and 0 <= z <= K - m
                and z == L - o
                and g == i - o == h - L
                and h == z + i
            )
            if prev:
                for j in ("in", "out"):
                    assert 0 <= x[t + "_" + j] - prev[t + "_" + j] <= m - prev["replacements"]
        assert (
            max(0, x["LW_out"] + x["W_out"] - L)
            <= x["common_omissions"]
            <= min(x["LW_out"], x["W_out"])
        )
        assert x["LW_minus_W"] == x["LW_hits"] - x["W_hits"]
        if prev:
            assert x["common_omissions"] >= prev["common_omissions"]
        prev = x
        if pct == 100:
            assert (
                x["LW_hits"] == ref[key, "LW"]
                and x["LW_in"] == int(a["cases_in"])
                and x["LW_out"]
                == int(a["cases_out"])
                == int(cells[key]["L_only"]) + int(cells[key]["L_W_only"])
            )
            di = int(b["cases_in"]) - x["W_in"]
            do = int(b["cases_out"]) - x["W_out"]
            assert (
                0 <= di <= N - M and 0 <= do <= N - M and di - do == ref[key, "W"] - x["W_hits"]
            )
            assert x["common_omissions"] <= int(cells[key]["L_only"])
            entry = entrants[key]
            assert M == int(entry["LW_entrants"]) and N == int(entry["W_entrants"])
            assert x["LW_in"] == int(entry["LW_cases"]) and x["W_in"] + di == int(
                entry["W_cases"]
            )
            out.append(
                [
                    *key,
                    M,
                    N,
                    N - M,
                    di,
                    do,
                    di - do,
                    x["LW_in"] - x["W_in"],
                    x["LW_minus_W"],
                    ref[key, "LW"] - ref[key, "W"],
                ]
            )
assert len(out) == 16
with (output / "decomposition.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "pop spec cv M W_original extra_replacements W_extra_in W_extra_out W_extra_net matched_in_LW_minus_W matched_hits_LW_minus_W original_hits_LW_minus_W".split()
    )
    w.writerows(out)
with (output / "decomposition.csv").open(encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
limits = {(k(r), r["metric"]): r for r in read("turnover/intervals.csv")}
metrics = ["raw_entrants", "matched_entrants", "matched_total"]
assert len(limits) == 80
with (output / "Figure_2.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["pop", "spec", "cv", "replacements"] +
                    [s+suffix for s in metrics for suffix in ("","_low","_high")])
    for row in rows:
        equal = -int(row["matched_in_LW_minus_W"])
        original = equal + int(row["W_extra_in"])
        vals = [limits[k(row), s] for s in metrics]
        assert [int(v["estimate"]) for v in vals] == [original, equal, -int(row["matched_hits_LW_minus_W"])]
        writer.writerow([*k(row), row["M"]] + [v[q] for v in vals for q in ("estimate","low","high")])
assert sum(int(row["matched_in_LW_minus_W"]) < 0 for row in rows) == 5
with (output / "entrant_sensitivity.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "subset", "settings", "budget", "W_more", "LW_more", "tie",
        "min_W_minus_LW", "max_W_minus_LW",
    ])
    for subset, selected in [
        ("all", rows),
        ("without_V_G", [r for r in rows if not (r["spec"].startswith("V") and r["cv"] == "G")]),
        ("T_S", [r for r in rows if r["spec"].startswith("T") and r["cv"] == "S"]),
    ]:
        for budget in ("original", "equal"):
            diff = [
                -int(r["matched_in_LW_minus_W"])
                + (int(r["W_extra_in"]) if budget == "original" else 0)
                for r in selected
            ]
            writer.writerow([
                subset, len(selected), budget, sum(x > 0 for x in diff),
                sum(x < 0 for x in diff), diff.count(0), min(diff), max(diff),
            ])

mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10.5})
ink, blue, red = "#192f43", "#086863", "#a33e16"
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.08))
fig.subplots_adjust(left=0.101, right=0.982, bottom=0.203, top=0.804, wspace=0.285)
for ax, (pop, title) in zip(axes, [("all","Full cohort"), ("refit","Retained cohort")]):
    keys = [k(x) for x in rows if x["pop"] == pop]
    assert len(keys) == 8
    ax.set(xlim=(-41, 58), ylim=(7.6, -0.6), xticks=[-40,-20,0,20,40],
           yticks=range(8), yticklabels=[s+"/"+c for _,s,c in keys])
    ax.set_title(title, fontsize=11.5, weight="bold", color=ink, pad=8)
    ax.tick_params(colors=ink, length=0, pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color="#d3dfe3", lw=.6, zorder=0)
    ax.axvline(0, color="#526778", lw=1.05)
    for i, key in enumerate(keys):
        if i%2 == 0:
            ax.axhspan(i-.5, i+.5, color="#edf3f5", zorder=-1)
        for label, dy, col, mk in [("raw_entrants",-.17,red,"o"),("matched_entrants",.17,blue,"s")]:
            b = limits[key, label]
            v, lo, hi = [float(b[m]) for m in ["estimate","low","high"]]
            assert lo <= v <= hi
            ax.errorbar(v,i+dy,xerr=[[v-lo],[hi-v]],fmt=mk,color=col,lw=1.45,
                        markersize=5.4,capsize=2.2,zorder=4)
fig.legend([Line2D([],[],color=c,marker=m,markersize=6) for c,m in [(red,"o"),(blue,"s")]],
           ["As ranked", "Equal replacements (M)"], ncol=2, loc="upper center",
           bbox_to_anchor=(.52,1.012), frameon=False, labelcolor=ink)
fig.text(.52,.023,"Difference in cases among entrants (W − LW)",ha="center", color=ink, fontsize=11)
save_figure(fig, "2")
