"""Ranking contrasts, partition stability and the capacity curves in Figure C.3."""

from pathlib import Path
from inputs import table_path
from plots import save_figure
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if not __debug__:
    raise RuntimeError("Run without -O")
D = Path(__file__).resolve().parents[1] / "results"
out = D.parent / "output"
for k in ["rows", "figures"]:
    (out / k).mkdir(exist_ok=True, parents=True)
r = D / "main"


def read(k, n):
    x = pd.read_csv(table_path(r / (k + ".csv")))
    assert len(x) == n and not x.isna().any().any(), k
    return x


def eq(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def emit(name, rows):
    (out / "rows" / (name + ".tex")).write_text(
        "".join(" & ".join(row) + r" \\" + "\n" for row in rows), encoding="utf8"
    )


K = ["pop", "spec", "cv", "seed"]
p = read("performance", 168).set_index(K + ["source"], verify_integrity=True)
l = read("lists", 1008).set_index(K + ["source", "q"], verify_integrity=True)
c = read("comparisons", 672).set_index(K + ["q", "change"], verify_integrity=True)
s = read("stability", 48).set_index(["pop", "spec", "cv", "q", "change"], verify_integrity=True)
b = read("paired", 120).set_index(["pop", "contrast", "metric"], verify_integrity=True)
f = read("folds", 220)
for (pop, cv, seed), t in f.groupby(["pop", "cv", "seed"]):
    assert len(t) == 5 and t.fold.nunique() == 5
    eq(
        t[["n", "events", "pt"]].sum(),
        [20264, 3003, 566] if pop == "all" else [18371, 2306, 345],
    )
pairs = read("pairs", 1080)
for (pop, k, v, seed, q, change), x in c.iterrows():
    j = (pop, k, v, seed)
    tag = change.split("-")[0]
    a, h = [l.loc[j + (t, q)] for t in ("L", tag)]
    u, w = [p.loc[j + (t,)] for t in ("L", tag)]
    for z in [a, h]:
        assert (
            z.seats == (u.n * q + 99) // 100
            and z.lo <= z.hits <= z.hi
            and z.pt_hits + z.pt_fp == z.pt_seats
        )
    eq(
        [x.net, x.min_net, x.max_net, x.delta_auc, x.pt_net, x.pt_fp_change],
        [
            h.hits - a.hits,
            h.lo - a.hi,
            h.hi - a.lo,
            w.auc - u.auc,
            h.pt_hits - a.pt_hits,
            h.pt_fp - a.pt_fp,
        ],
    )
    assert abs(x.turnover * a.seats - round(x.turnover * a.seats)) < 1e-8


def get(k, v, tag="LW-L"):
    t = c.loc[(pop, k, v, 0, 10, tag)]
    return np.array([t.delta_auc, t.net / (3003 if pop == "all" else 2306)])


def check(name, expected):
    for m, x in zip(["auc", "recall10"], expected):
        a = b.loc[(pop, name, m)]
        eq(a.point, x)
        assert a.low <= a.high


for pop in ["all", "refit"]:
    for v in "GS":
        for k in ["T10", "T26", "V10", "V26"]:
            for tag in ["LW-L", "W-L"]:
                check(k + "_" + v + "_" + tag, get(k, v, tag))
        for g in "VT":
            check(v + "_" + g + "_10minus26", get(g + "10", v) - get(g + "26", v))
        for w in ["10", "26"]:
            check(v + "_" + w + "_VminusT", get("V" + w, v) - get("T" + w, v))
    for w in ["10", "26"]:

        def dv(g):
            return get(g + w, "S") - get(g + w, "G")

        for g in "VT":
            check(g + w + "_SminusG", dv(g))
        check(w + "_interaction_SminusG_VminusT", dv("V") - dv("T"))
for (pop, k, v, q, tag), x in s.iterrows():
    t = pd.DataFrame([c.loc[(pop, k, v, i, q, tag)] for i in range(1, 11)])
    g = pairs[(pairs["pop"] == pop) & (pairs.spec == k) & (pairs.cv == v) & (pairs.q == q)]
    assert len(g) == 45 and len(g.drop_duplicates(["i", "j"])) == 45
    eq(
        x.values,
        [
            g.churn.mean(),
            g.churn.min(),
            g.churn.max(),
            t.turnover.mean(),
            t.turnover.min(),
            t.turnover.max(),
            t.net.mean(),
            t.net.min(),
            t.net.max(),
            (t.net > 0).sum(),
            t.min_net.min(),
            t.delta_auc.mean(),
            (t.delta_auc > 0).sum(),
        ],
    )
def label(pop):
    return "Full" if pop == "all" else "Retained"


stab = []
detail = []
for pop in ["all", "refit"]:
    for k, v in [("V10", "G"), ("T10", "S")]:
        j = pop, k, v, 0
        for src in ["L", "W", "LW"]:
            t = l.loc[j + (src, 10)]
            a = p.loc[j + (src,)]
            detail.append(
                [
                    label(pop),
                    k + "/" + v,
                    src,
                    f"{a.auc:.4f}",
                    f"{a.ap:.3f}",
                    str(t.hits),
                    str(t.pt_hits),
                    str(t.pt_fp),
                ]
            )
        x = s.loc[pop, k, v, 10, "LW-L"]

        def ran(m, a, z):
            return f"{100*m:.2f} ({100*a:.2f}--{100*z:.2f})"

        stab.append(
            [
                label(pop),
                k + "/" + v,
                ran(x.baseline_pair_mean, x.pair_min, x.pair_max),
                ran(x.change_mean, x.change_min, x.change_max),
                f"{x.net_min:.0f} to {x.net_max:.0f}",
            ]
        )
for name, vals in [("decision", detail), ("stability", stab)]:
    emit(name, vals)
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bbcad4",
    }
)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True)
for ax, pop in zip(axs, ["all", "refit"]):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e8ef")
    ax.axhline(0, color="#455669", lw=1)
    for k, v, color, offset, m, line in [
        ("V10", "G", "#086a72", -0.38, "o", "--"),
        ("T10", "S", "#b24a18", 0.38, "s", ":"),
    ]:
        qq = np.arange(5, 31, 5)
        t = pd.DataFrame([s.loc[pop, k, v, q, "W-L"] for q in qq])
        ax.vlines(qq + offset, t.net_min, t.net_max, color=color, lw=1.8)
        ax.plot(
            qq + offset,
            t.net_mean,
            color=color,
            marker=m,
            ms=5,
            linestyle=line,
            label=k + "/" + v,
            lw=1.35,
        )
    ax.set_title(label(pop) + " cohort", fontweight="bold", loc="left")
    ax.set_xticks(qq)
    ax.set_xlabel("Advising capacity (%)")
span = s.xs("W-L", level="change")
axs[0].set_ylim(np.floor(span.net_min.min()/10)*10-5, np.ceil(span.net_max.max()/10)*10+10)
axs[0].set_ylabel("Net change in cases selected")
axs[1].legend(frameon=False, ncol=2, loc="upper center")
fig.tight_layout()
save_figure(fig, "D2", bbox_inches="tight")
a = c.reset_index()
a = a[(a["pop"] == "all") & (a.spec == "V10") & (a.cv == "G") & (a.change == "W-L")]
x = a.pivot(index="seed", columns="q", values="net")
assert len(x) == 11 and (x[5] < 0).all() and (x[10] > 0).all()
assert (a.loc[a.q == 5, "max_net"] >= 0).sum() == 1 and (a.loc[a.q == 10, "min_net"] > 0).all()
for q in [5, 10]:
    for tag in ["W", "L"]:
        assert l.loc["all", "V10", "G", 0, tag, q].seats == {5: 1014, 10: 2027}[q]
w = pd.read_csv(table_path(D / "window/cutoff_performance.csv")).pivot(
    index="cutoff_month", columns="inputs", values="AUC"
)
eq(np.round(w.registration_lms_wifi - w.registration_lms, 4), [-0.0003, 0.0022, 0.0046, 0.0046])
q = pd.read_csv(table_path(D / "window/cutoff_allocation.csv"))
eq(q.wifi_events_selected - q.base_events_selected, q.net_event_change)
eq(q.loc[q.capacity == 0.1, "net_event_change"], [17, 11, 28, 18])
