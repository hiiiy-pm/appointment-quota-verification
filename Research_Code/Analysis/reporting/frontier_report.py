"""Paired workload, exit probabilities and audit timings."""

from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from decision_figures import OUT, amber, blue, grey, plt, save
from verification_report import fmt, rows

source = OUT / "frontier"
dest = OUT / "article"
labels = ["fixed", "-5", "-3", "-1", "0", "1", "3", "5"]
names = ["random", "screen", "priority", "initial", "adaptive", "oracle"]
sets = {0: "First", 500000: "Second", 1000000: "Third", 1500000: "Fourth"}
observations = pd.read_csv(source / "checks.csv", dtype={"offset": str})
policies = [*names[:-1], "original", "newcomer"]
mask_key = ["seed_offset", "term", "design", "trial"]
assert len(observations) == 35200 and not observations.duplicated(mask_key + ["offset"]).any()
assert observations.groupby(mask_key).size().eq(22).all()
assert observations[policies].isin(range(41)).all().all()
assert observations[policies].min(axis=1).ge(observations.oracle).all()
assert observations[policies].eq(0).eq(observations.oracle.eq(0), axis=0).all().all()
assert observations["equal"].eq(observations.truth.eq(observations.target)).all()
observations["sample"] = np.where(observations.seed_offset < 1000000, "Main", "Repeat")
cost = observations[observations.offset.isin(labels)].copy()
keys = ["term", "design", "trial", "offset"]
assert len(cost) == 12800 and not cost.duplicated(["seed_offset"] + keys).any()
assert set(cost.seed_offset) == set(sets)
assert cost[names].isin(range(41)).all().all() and cost.equal.isin([0, 1]).all()
assert cost[names[:-1]].min(axis=1).ge(cost.oracle).all()
assert cost.loc[cost.offset == "fixed", names].eq(0).all().all()
assert cost.loc[cost.offset == "0", "priority"].equals(
    cost.loc[cost.offset == "0", "initial"]
)
base = cost.query("seed_offset==0").set_index(keys)
old = pd.read_csv(OUT / "joint/checks.csv").pivot(
    index=keys, columns="policy", values="checks"
)
assert base[old.columns].sort_index().equals(old.sort_index())
cost["series"] = cost.seed_offset.map(sets)
cost["sample"] = np.where(cost.seed_offset < 1000000, "Main", "Repeat")
cost["effect"] = cost.initial - cost.adaptive
cost["first_gain"] = cost.priority - cost.initial


def label(x):
    return (
        "Fixed"
        if x == "fixed"
        else "$0$"
        if x == "0"
        else "$" + format(int(x), "+d") + "$"
    )


def compare(f):
    """Paired workload, in checks. Positive effects favour repeated group choice."""
    diff = f.effect
    result = dict(
        n=len(f),
        **f[names].mean().to_dict(),
        initial_gain=int(f.first_gain.sum()),
        net=int(diff.sum()),
        saved=int(diff.clip(lower=0).sum()),
        extra=int((-diff).clip(lower=0).sum()),
        fewer=int((diff > 0).sum()),
        same=int((diff == 0).sum()),
        more=int((diff < 0).sum()),
        unequal_changed=int(((diff != 0) & (f.equal == 0)).sum()),
        vs_priority_fewer=int((f.priority > f.adaptive).sum()),
        vs_priority_more=int((f.priority < f.adaptive).sum()),
    )
    result.update(
        {
            p + "_min": int((f[p] == f.oracle).sum())
            for p in ["priority", "initial", "adaptive"]
        }
    )
    assert result["net"] == result["saved"] - result["extra"]
    assert result["net"] + result["initial_gain"] == (f.priority - f.adaptive).sum()
    assert result["fewer"] + result["same"] + result["more"] == len(f)
    return result


frame_rows, set_rows, quota_rows, intake_rows, plot_rows = [], [], [], [], []
for seed, block in cost.groupby("seed_offset"):
    assert len(block) == 3200 and block.groupby(keys[:-1]).size().eq(8).all()
    assert block.groupby(["term", "design", "offset"]).size().eq(50).all()
    series = sets[seed]
    sub = block[block.offset == "0"]
    for design, f in sub.groupby("design"):
        frame_rows.append(
            dict(
                series=series,
                design=design,
                **f[names].mean().to_dict(),
                saving=(f.screen - f.priority).mean(),
            )
        )
    for tag in labels:
        f = block[block.offset == tag]
        assert len(f) == 400
        set_rows.append(dict(series=series, offset=tag, **compare(f)))
    delta = sub.screen - sub.priority
    mask = sub.design.eq("cutoff")
    print(
        series, "priority saving, cutoff/all", int(delta[mask].sum()), int(delta.sum())
    )
    if seed < 1000000:
        assert (delta[mask].sum(), delta.sum()) == (
            (685, 721) if seed == 0 else (716, 871)
        )

for sample, block in cost.groupby("sample"):
    local = block[block.offset != "fixed"]
    for tag in labels:
        f = block[block.offset == tag]
        assert len(f) == 800
        quota_rows.append(dict(sample=sample, offset=tag, **compare(f)))
        if tag == "1":
            assert f.loc[f.effect != 0, "equal"].eq(1).all()
        if tag in ("-5", "-3", "3", "5"):
            assert f.effect.eq(0).all()
    for term, f in local.groupby("term"):
        intake_rows.append(dict(sample=sample, term=term, **compare(f)))
        for tag in labels[1:]:
            h = f[f.offset == tag]
            assert len(h) == 400
            plot_rows.append(dict(sample=sample, term=term, offset=tag, **compare(h)))
    assert len(local) == 5600
    sums = tuple(local[["priority", "initial", "adaptive"]].sum())
    assert sums == (
        (48758, 42939, 42840) if sample == "Main" else (48644, 42631, 42658)
    )
    print(sample, "priority, initial, adaptive totals", sums)
    print(sample, "offset +1", compare(block[block.offset == "1"]))

by_frame = []
for (sample, design), part in cost.loc[cost.offset != "fixed"].groupby(["sample", "design"]):
    assert len(part) == 1400
    totals = {key: int(part[key].sum()) for key in names}
    by_frame.append(dict(sample=sample, design=design, pairs=len(part), **totals,
                         screening_gain=totals["random"] - totals["screen"],
                         rank_gain=totals["screen"] - totals["priority"],
                         initial_gain=totals["priority"] - totals["initial"],
                         net=totals["initial"] - totals["adaptive"]))
by_frame = pd.DataFrame(by_frame)
for name, block in by_frame.groupby("sample"):
    gains = block[["screening_gain", "rank_gain", "initial_gain", "net"]].sum()
    assert tuple(gains) == ((18891, 4774, 5819, 99) if name == "Main"
                            else (19143, 4487, 6013, -27))
    assert block.loc[block.design == "holders", ["initial_gain", "net"]].eq(0).all().all()
    print(name, "initial saving by sampling frame", dict(zip(block.design, block.initial_gain)))

group = pd.DataFrame(frame_rows)
summary = pd.DataFrame(set_rows)
pooled = pd.DataFrame(quota_rows)
terms = pd.DataFrame(intake_rows)
effects = pd.DataFrame(plot_rows)
for df, file in [
    (group, "strata"),
    (by_frame, "choice_by_frame"),
    (summary, "paired_checks"),
    (pooled, "choice_by_quota"),
    (terms, "choice_by_intake"),
    (effects, "choice_by_quota_intake"),
]:
    df.to_csv(OUT / (file + ".csv"), index=False)
main = pooled[pooled["sample"] == "Main"]
assert main.vs_priority_fewer.sum() == 741 and main.vs_priority_more.sum() == 0
assert tuple(main[["fewer", "same", "more"]].sum()) == (
    65,
    6323,
    12,
)
assert tuple(terms.net) == (249, -150, 211, -238)
table_names = ["random", "screen", "priority", "original", "newcomer", "initial", "adaptive", "oracle"]
table = (cost[cost["sample"] == "Main"].groupby("offset")[table_names].mean()
         .reindex(labels).reset_index())
assert table[table_names].notna().all().all()
table.to_csv(dest / "Table_7.csv", index=False)
rows(
    "policy_rows",
    [
        [label(t), *[fmt(x) for x in vals]]
        for t, *vals in table.itertuples(index=False, name=None)
    ],
)
rows(
    "strata",
    [
        [
            r.series,
            r.design.capitalize(),
            *[fmt(getattr(r, k)) for k in names],
            fmt(r.saving),
        ]
        for r in group.itertuples()
        if r.series in ("First", "Second")
    ],
)
rows(
    "adaptive",
    [
        [
            r.series,
            label(r.offset),
            fmt(r.priority),
            fmt(r.initial),
            fmt(r.adaptive),
            fmt(r.oracle),
            r.vs_priority_fewer,
            r.priority_min,
            r.initial_min,
            r.adaptive_min,
        ]
        for r in summary.itertuples()
        if r.offset != "fixed" and r.series in ("First", "Second")
    ],
)
rows(
    "intake_choice",
    [
        [
            r.sample,
            "February" if r.term == "B" else "October",
            r.n,
            *[
                f"{int(round(getattr(r, k) * r.n)):,}"
                for k in ["priority", "initial", "adaptive"]
            ],
            r.fewer,
            r.same,
            r.more,
            (f"${r.net:+d}$" if r.net else "0"),
        ]
        for r in terms.itertuples()
    ],
)
rows(
    "repeated_choice",
    [
        [
            r.sample,
            label(r.offset),
            fmt(r.initial, 4),
            fmt(r.adaptive, 4),
            r.fewer,
            r.same,
            r.more,
            r.saved,
            r.extra,
            (f"${r.net:+d}$" if r.net else "0"),
        ]
        for r in pooled.itertuples()
        if r.offset != "fixed"
    ],
)
rows(
    "one_above",
    [
        [
            r.series,
            fmt(r.priority, 4),
            fmt(r.initial, 4),
            fmt(r.adaptive, 4),
            fmt(r.oracle, 4),
            r.initial_min,
            r.adaptive_min,
            r.saved,
            r.extra,
        ]
        for r in summary.itertuples()
        if r.offset == "1"
    ],
)

extra = pd.read_csv(OUT / "joint/orders.csv").merge(
    base[["priority"]].reset_index(), on=keys, validate="many_to_one"
)
other = extra[(extra.offset == "0") & (extra.design != "cutoff")]
assert (
    len(other) == 6000
    and sum((other.screen - other.priority).groupby(other.repeat).mean() > 0) == 10
)
print(
    "Non-cutoff checks over 20 orders", other[["screen", "priority"]].mean().to_dict()
)
risk = pd.read_csv(source / "exit_caps.csv")
assert risk.cap.tolist() == list(range(59))
for row in risk.itertuples():
    j = min(row.cap, 7)
    assert (row.certain_new, row.tied, row.tied_new, row.draws) == (
        139 - j,
        168,
        139,
        4 + j,
    )
    # The hypergeometric tail counts originals.
    a = sum(comb(29, i) * comb(139, 4 + j - i) for i in range(7, 5 + j))
    assert (
        a == row.favourable
        and row.total == comb(168, 4 + j)
        and abs(row.upper - a / row.total) < 1e-15
    )
rows(
    "caps",
    [
        [
            r.cap if r.cap != 7 else "7--58",
            r.above_cut,
            r.certain_new,
            r.draws,
            f"{r.favourable:,}",
            f"{r.total:,}",
            f"{100 * r.upper:.8f}",
        ]
        for r in risk.head(8).itertuples()
    ],
)
fields = ["p", "n", "seed", "start", "target"]
matched = []
for folder in ("", "replication", "followup", "repeat"):
    s = pd.read_csv(Path("performance") / folder / "scale.csv").set_index(fields)
    dp = s[s.method == "DP"]
    ip = s[(s.method == "IP") & (s.status == "optimal")]
    assert (
        len(dp) == 45
        and dp.cost.sum() == 8405
        and (ip.cost == dp.loc[ip.index].cost).all()
    )
    assert (
        sum(dp.cost > abs(dp.index.get_level_values(4) - dp.index.get_level_values(3)))
        == 44
    )
    matched.append(ip.index)
    if folder == "":
        initial = s
joint = matched[0].intersection(matched[1]).intersection(matched[2])
assert len(joint) == 30
times = []
for method in ["DP", "IP"]:
    x = initial[initial.method == method].loc[joint]
    times.append([method, len(x), x.total.median(), (x.total + x.replay).median()])
pd.DataFrame(
    times, columns=["method", "systems", "through_path_ms", "through_replay_ms"]
).to_csv(OUT / "audit_times.csv", index=False)
print("Matched audit times", times)
assert np.allclose(
    [r[2:] for r in times],
    [[1.46855, 10.4024], [189.61845, 201.4622]],
    rtol=0,
    atol=1e-9,
)
assert len(pd.read_csv(OUT / "cost_rows.tex", sep="&", header=None).columns) == 11
assert len(pd.read_csv(OUT / "policy_rows.tex", sep="&", header=None).columns) == 9
def possible(first=None, second=None):
    ans = set()
    for x, y in product([False, True], repeat=2):
        if (first is not None and first != x) or (second is not None and second != y):
            continue
        sequence = ("N" if x else "") + ("O" if y else "") + "ONON"
        ans.add(sequence[:3].count("N"))
    return ans


assert possible() == {1, 2} and possible(True, True) == {1}
assert (
    possible(first=False) == {1}
    and possible(second=False) == {1, 2}
    and possible(False, False) == {1}
)


# Keep the policies and offsets of a mask together in every replicate.
observations["active"] = observations.priority.gt(0)
z = observations
z["pending"] = ~z.target.between(z.common_low, z.common_high)
z["ambiguous"] = z.target.between(z.entry_low, z.entry_high) & z.entry_low.ne(z.entry_high)
assert z.active.eq(z.pending | z.ambiguous).all()
z["feasibility"] = z.pending & ~z.ambiguous
z["direction"] = z.ambiguous & ~z.pending
z["both"] = z.ambiguous & z.pending
contrasts = {"PI": ("priority", "initial"), "IA": ("initial", "adaptive"),
             "IO": ("initial", "original"), "IN": ("initial", "newcomer"),
             "PA": ("priority", "adaptive")}
for key, (left, right) in contrasts.items():
    observations[key] = observations[left] - observations[right]
local = observations[observations.offset.isin(labels[1:])]
levels = observations[~observations.offset.isin(labels[1:])]
measures = list(contrasts)
rng = np.random.default_rng(20261228)
intervals = []
reps = 20000


def resample(part, sample, term, tag):
    f = part.groupby(mask_key)[measures].mean().reset_index()
    f["module"] = np.where(f.design == "module", f.trial % np.where(f.term == "B", 3, 6), -1)
    draws = np.zeros((reps, len(measures)))
    for _, g in f.groupby(["term", "design", "seed_offset", "module"]):
        n = len(g)
        mult = rng.multinomial(n, np.full(n, 1 / n), size=reps)
        draws += mult @ g[measures].values
    draws /= len(f)
    for i, name in enumerate(measures):
        lo, hi = np.quantile(draws[:, i], [.025, .975])
        intervals.append([sample, term, tag, name, len(f), f[name].mean(), lo, hi])


for sample, part in local.groupby("sample"):
    resample(part, sample, "Both", "seven")
    for term, unit in part.groupby("term"):
        resample(unit, sample, term, "seven")
    for term, tag in [("B", "pct13"), ("B", "pct14"), ("J", "pct27")]:
        selected = levels[(levels["sample"] == sample) & (levels.term == term) & (levels.offset == tag)]
        resample(selected, sample, term, tag)

ci = pd.DataFrame(intervals, columns=["sample", "term", "setting", "contrast", "masks", "mean", "lower", "upper"])
ci.to_csv(OUT / "paired_intervals.csv", index=False)
summary = local.groupby(["sample", "term"])[table_names].sum()
summary.to_csv(OUT / "order_totals.csv")
by_offset = local.groupby(["sample", "term", "offset"])[table_names + measures].sum()
by_offset.to_csv(OUT / "order_by_offset.csv")
assert local.loc[local.offset.isin(["1", "3", "5"]), "IO"].eq(0).all()
assert local.loc[local.offset.isin(["-1", "-3", "-5"]), "IN"].eq(0).all()
grid = levels.groupby(["sample", "term", "offset"]).agg(
    masks=("target", "size"), quota=("target", "first"), active=("active", "mean"),
    feasibility=("feasibility", "mean"), direction=("direction", "mean"), both=("both", "mean"),
    **{name: (name, "mean") for name in table_names}).reset_index()
assert len(grid) == 60 and grid.masks.eq(400).all()
assert levels.groupby(["term", "offset"]).target.nunique().eq(1).all()
assert (observations.groupby("term").max_quota.first().tolist() == [99, 197])
assert all(observations.groupby("term").max_quota.nunique() == 1)
grid.to_csv(OUT / "quota_sensitivity.csv", index=False)
intakes = {"B": "February", "J": "October", "Both": "Both"}
stops = pd.read_csv(OUT / "stopping.csv")
assert stops.decided.sum() + stops["tie-dependent"].sum() + stops.check.sum() + stops.infeasible.sum() == 1650192
rows("stopping", [[str(rec.n), *[f"{value:,}" for value in rec[1:]]] for rec in stops.itertuples(index=False)])
rows("fixed_orders", [[s, intakes[t], *[f"{int(q):,}" for q in row]]
                      for (s, t), row in summary.iterrows()])
seven = ci[ci.setting == "seven"].set_index(["sample", "term", "contrast"])


def ci_cell(record):
    return f"{fmt(record['mean'], 4)} [{fmt(record.lower, 4)}, {fmt(record.upper, 4)}]"


rows("mask_intervals", [
    [s, intakes[t], *[ci_cell(seven.loc[(s, t, key)]) for key in ("PI", "IA", "IO")]]
    for s in ("Main", "Repeat") for t in ("B", "J", "Both")
])
for sample in ("Main", "Repeat"):
    cells = []
    for term in ("B", "J"):
        f = grid[(grid["sample"] == sample) & (grid.term == term)].set_index("offset")
        for tag in ["no_exit-1", "no_exit", "no_exit+1", "pct10", "pct12", "pct13", "pct14",
                    "pct15", "fixed", "pct22", "pct24", "pct25", "pct26", "pct27", "pct28"]:
            g = f.loc[tag]
            design = {"fixed": "20", "no_exit": "$e_0$", "no_exit+1": "$e_0+1$",
                      "no_exit-1": "$e_0-1$"}.get(tag, tag[3:])
            cells.append([intakes[term][:3], design, int(g.quota), fmt(100 * g.active),
                          *[fmt(g[key], 3) for key in table_names[2:]]])
    rows("targets_" + sample.lower(), cells)

cases = pd.read_csv(source / "case_overlap.csv")
assert set(cases.strategy) == {"W", "LW"} and len(cases) == 2
original_table = pd.read_csv(dest / "Table_8.csv", dtype=str)
for entry in cases.itertuples():
    assert entry.removed == entry.added == abs(entry.ranked_new - entry.exact_new)
    assert entry.ranked_cases - entry.cases_removed == entry.cases_common
    assert entry.exact_cases - entry.cases_added == entry.cases_common
    for name, new, positive in (("Flexible", entry.ranked_new, entry.ranked_cases),
                                ("Fixed", entry.exact_new, entry.exact_cases)):
        line = original_table[(original_table.List == entry.strategy) & (original_table.Turnover == name)].iloc[0]
        assert int(line["Entrants after"]) == new and int(line["Cases after"]) == positive
rows("case_overlap", [[rec.strategy, *rec[1:]] for rec in cases.itertuples(index=False)])
cases.to_csv(OUT / "case_overlap.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(7.58, 2.60), sharey=True,
                         gridspec_kw={"wspace": .25})
series = [("PI", "A   Initial choice", "Priority − Initial", (-.10, 1.98), [0, .5, 1, 1.5]),
          ("IO", "B   Fixed preference", "Initial − Original", (-1.99, .47), [-1.5, -1, -.5, 0]),
          ("IA", "C   Further updates", "Initial − Adaptive", (-.13, .13), [-.1, 0, .1])]
for ax, (contrast, title, label_text, limits, ticks) in zip(axes, series):
    ax.axvline(0, color=grey, lw=.8, zorder=0)
    ax.grid(axis="x", lw=.55, alpha=.22)
    ax.axhspan(1.56, 2.45, color="#EEF3F5", zorder=-1)
    for sample, marker, color, dy in [("Main", "o", blue, -.14), ("Repeat", "s", amber, .14)]:
        data = seven.loc[[(sample, t, contrast) for t in ("B", "J", "Both")]]
        y = np.arange(3) + dy
        ax.hlines(y, data.lower, data.upper, lw=1.65, color=color)
        for bound in (data.lower, data.upper):
            ax.vlines(bound, y - .064, y + .064, color=color, lw=1.0)
        ax.scatter(data["mean"], y, marker=marker, s=18, color=color, label=sample, zorder=3)
    ax.set_title(title, loc="left", fontsize=8.8)
    ax.set(xlim=limits, xticks=ticks, xlabel=label_text, ylim=(2.46, -.46),
           yticks=[0, 1, 2], yticklabels=["February", "October", "Both"])
    ax.tick_params(axis="both", length=2, labelsize=7.8)
    ax.set_axisbelow(True)
axes[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(.50, -.29),
               frameon=False, columnspacing=1.7, handletextpad=.24)
save(fig, "article/Figure_6")


fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.6), sharey=True, gridspec_kw={"wspace": .11})
shares = [10, 12, 13, 14, 15, 20, 22, 24, 25, 26, 27, 28]
order = ["fixed" if i == 20 else f"pct{i}" for i in shares]
components = [("direction", blue, "Entry"), ("feasibility", amber, "Feasibility"),
              ("both", "#8595AD", "Both")]
for ax, term in zip(axs, ["B", "J"]):
    panel = grid[grid.term == term].set_index(["sample", "offset"])
    main = panel.loc["Main"].loc[order]
    repeat = panel.loc["Repeat"].loc[order]
    prev = np.zeros(len(order))
    x = np.arange(len(order))
    for key, col, text in components:
        y = main[key].to_numpy() * 100
        ax.bar(x, y, bottom=prev, width=.67, color=col, zorder=2)
        prev += y
    assert np.allclose(prev, main.active * 100)
    ax.scatter(x, repeat.active * 100, marker="D", s=15, edgecolor="#162F45",
               facecolor="white", linewidth=.9, zorder=3)
    ax.set(xticks=x, xticklabels=shares, yticks=[0, 25, 50, 75, 100],
           ylim=(-4, 102), xlim=(-.62, len(order) - .38), xlabel="Target share of capacity (%)")
    ax.grid(axis="y", alpha=.25)
    ax.tick_params(axis="both", length=2, labelsize=7.7)
    ax.set_title(("A   " if term == "B" else "B   ") + intakes[term], loc="left")
axs[0].set_ylabel("Masks requiring a check (%)")
legend = [Patch(facecolor=col, label=text) for _, col, text in components]
legend.append(Line2D([], [], ls="", marker="D", ms=4, color="#162F45", mfc="white", label="Repeat total"))
fig.legend(handles=legend, ncol=4, frameon=False, loc="upper center",
           bbox_to_anchor=(.5, -.105), columnspacing=1.6, handletextpad=.55)
save(fig, "quota_activation")
