from pathlib import Path
from inputs import table_path
from plots import save_figure
import pandas as pd, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bbc6ce",
        "text.color": "#152e46",
        "axes.labelcolor": "#152e46",
        "xtick.color": "#26405a",
        "ytick.color": "#26405a",
        "axes.axisbelow": True,
    }
)
D = Path(__file__).resolve().parents[1] / "results"
R = D / "context"
O = D.parent / "output"
for k in ["rows", "figures"]:
    (O / k).mkdir(exist_ok=True, parents=True)


def read(k):
    return pd.read_csv(table_path(R / (k + ".csv")))


def eq(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def emit(name, rows):
    (O / "rows" / (name + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    )


def ci(v, l, h, n=4):
    return f"${v:+.{n}f}$ (${l:.{n}f}$ to ${h:.{n}f}$)"


fields = pd.read_csv(table_path(D / "main/fields.csv"))
manifest = read("predictor_manifest")
blocks = fields.groupby("block", sort=False).field.agg(list).to_dict()
for block, source, start in [("reg10", "T10", 0), ("load16", "T26", 10), ("LMS", "L", 0), ("wifi", "W", 0)]:
    features = manifest.loc[manifest.block == block].sort_values("position")
    assert features.feature.tolist() == blocks[source][start:]
assert blocks["LW"] == blocks["L"] + blocks["W"]
assert blocks["V26"] == blocks["V10"] + blocks["T26"][10:]
assert blocks["T26"][:10] == blocks["T10"]

l = read("list_changes")
c = read("calibration")
assert len(l) == 6 and len(c) == 12 and c.converged.all()
assert set(l["mode"]) == set(c["mode"]) == {"all", "refit"}
assert l.capacity.eq(0.1).all()
assert not c.duplicated(["mode", "inputs", "group"]).any()
assert set(c.inputs) == {"base", "plus_wifi"}
for data in (c, l):
    assert data.block.eq("both").all() and data.model.eq("HGB").all()
    assert set(data.group) == {"all", "PT", "FT"}
assert (l.net_hits + l.net_FP == l.after - l.before).all()
for key, t in l.groupby(["block", "mode", "model", "capacity"]):
    t = t.set_index("group")
    a = t.loc["all"]
    for f in ["n", "events", "before", "after", "net_hits", "net_FP", "swaps_in", "swaps_out"]:
        eq(a[f], t.loc["PT", f] + t.loc["FT", f])
    eq(a.before, np.ceil(a.n * key[-1]))
    eq(a.before, a.after)
    for x in ["pre", "post"]:
        for g in ["PT", "FT"]:
            v = t.loc[g]
            eq(
                v["before" if x == "pre" else "after"],
                v.events * a[x + "_" + g + "TPR"] + (v.n - v.events) * a[x + "_" + g + "FPR"],
            )
        for k in ["FPR", "TPR"]:
            eq(a[x + "_" + k + "gap"], a[x + "_PT" + k] - a[x + "_FT" + k])
    for label in ("base", "plus_wifi"):
        cal = c[(c["mode"] == key[1]) & (c.inputs == label)].set_index("group")
        for field in ("n", "events"):
            eq(cal.loc[t.index, field], t[field])

modes = {"all": "All", "refit": "New folds"}
z = l
emit(
    "cal",
    [
        [
            modes[v.mode],
            v.group,
            "Added" if v.inputs == "plus_wifi" else "Base",
            v.n,
            v.events,
            f"{v.OE:.3f}",
            f"{v.slope:.3f}",
            f"{v.brier:.4f}",
        ]
        for v in c.itertuples()
    ],
)
privacy = read("privacy_pooled")
matched = read("privacy_matched")
assert len(privacy) == len(matched) == 9 and matched.strata.eq("load").all()
assert privacy.cap.eq(0.01).all() and (privacy.FPR <= privacy.cap).all()
assert set(privacy.inputs) == set(matched.inputs) and privacy.inputs.is_unique
assert matched.draws.eq(1000).all()
rows = []
for v in read("privacy_increments").itertuples():
    x = matched[matched.strata == v.strata].set_index("inputs")
    eq(
        v.delta,
        x.loc["lms_wifi" if v.base == "lms" else v.base.replace("lms", "all"), "pair_auc"]
        - x.loc[v.base, "pair_auc"],
    )
labels = [
    "Wi-Fi",
    "LMS",
    "LMS + Wi-Fi",
    "Registration (10)",
    "10 + LMS",
    "10 + LMS + Wi-Fi",
    "Registration (26)",
    "26 + LMS",
    "26 + LMS + Wi-Fi",
]
for label, v in zip(labels, privacy.itertuples(), strict=True):
    w = matched[(matched.strata == "load") & (matched.inputs == v.inputs)].iloc[0]
    rows.append(
        [
            label,
            f"{v.auc:.3f}",
            f"{v.AP:.3f}",
            f"{v.TPR*100:.2f}",
            f"{w.pair_auc:.3f} ({w.low:.3f}--{w.high:.3f})",
            f"{w.equal_auc:.3f}",
        ]
    )
emit("privacy", rows)
cov = read("coverage_adjusted")
yearly = read("coverage_by_year")
eq(yearly["count"] / yearly.n, yearly.share)
for _, part in yearly.groupby(["missing", "PT"]):
    pool = part[part.year == "pooled"]
    assert len(pool) == 1 and len(part) == 3
    for field in ("count", "n"):
        eq(pool[field].iloc[0], part.loc[part.year != "pooled", field].sum())
assert cov.draws.eq(1000).all()
degree = read("degree_summary").iloc[0]
assert 0 < degree.positive <= degree.eligible

risk = read("risk_contrasts")
out = read("outcome_groups")
definition = read("outcomes").set_index("field")
primary = out.loc[(out["sample"] == "all") & (out.outcome == "main")]
eq(primary.events.sum(), definition.loc["cred_pend_sup_tit", "events"])
assert risk.draws.eq(1000).all()
eq(out.events_missing / out.n_missing, out.risk_missing)
eq((out.events - out.events_missing) / (out.n - out.n_missing), out.risk_recorded)
rows = []
for k, name in [
    ("main", "Primary"),
    ("gt6", "Over six credits"),
    ("exclude_possible_completions", "Completions excluded"),
    ("absent", "Any absence"),
    ("post_alert_restriction", "Year-end restriction"),
]:
    u = out[(out["sample"] == "all") & (out.outcome == k)]
    h = risk[
        (risk["sample"] == "all") & (risk.outcome == k) & (risk.metric == "RD_PT_minus_FT")
    ].iloc[0]
    eq(h.value, u.set_index("PT").RD[1] - u.set_index("PT").RD[0])
    rows.append(
        [
            name,
            f"{u.n.sum():,}",
            f"{u.events.sum():,}",
            ci(h.value * 100, h.low * 100, h.high * 100, 1),
        ]
    )
emit("risk", rows)
blue = "#20648D"
orange = "#b54b21"
green = "#007968"


def save(name):
    save_figure(
        plt.gcf(),
        {"allocation": "G1", "coverage": "G2"}[name],
        bbox_inches="tight",
        pad_inches=0.1,
    )
    plt.close()


def panel(ax, label):
    ax.grid(axis="x", color="#e4e9ee")
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_title(label, loc="left", fontsize=10, fontweight="bold", pad=12)


fig, ax = plt.subplots(figsize=(6.85, 2.65))
panel(ax, "Odds of no activity record, part-time versus full-time")
for j, (t, col, mark) in enumerate([("no_wifi", blue, "o"), ("no_lms", orange, "s")]):
    a = cov[cov.missing == t]
    y = np.arange(5)[::-1] + (0.13 if j == 0 else -0.13)
    ax.errorbar(
        a.OR,
        y,
        xerr=[a.OR - a.low, a.high - a.OR],
        fmt=mark,
        ms=5,
        capsize=2,
        color=col,
        label=["Wi-Fi", "LMS"][j],
    )
ax.set_yticks(
    range(5), ["Load, degree and year", "Load and degree", "Degree", "Load", "Unadjusted"]
)
ax.axvline(1, color="#596572", lw=0.9, ls="--")
ax.set_xlim(0.4, 3.35)
ax.set_ylim(-0.5, 4.45)
ax.tick_params(labelsize=10)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=10)
ax.set_xlabel("Odds ratio with 95% interval", fontsize=10, labelpad=5)
save("coverage")
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw={"wspace": 0.34})
for ax, m, title in zip(
    axs, ["all", "refit"], ["A   All students", "B   After exclusion and refitting"]
):
    panel(ax, title)
    a = z[(z["mode"] == m) & (z.group == "all") & (z.capacity == 0.1)].iloc[0]
    for i, k in enumerate(["PTTPR", "FTTPR", "PTFPR", "FTFPR"]):
        v, w = a["pre_" + k] * 100, a["post_" + k] * 100
        ax.plot([v, w], [3 - i] * 2, color="#859aaa", lw=2)
        ax.scatter([v], [3 - i], s=36, facecolors="white", edgecolors=blue, zorder=3)
        ax.scatter([w], [3 - i], s=22, color=orange, zorder=4)
        ax.text(61, 3 - i, f"{v:.1f} → {w:.1f}", va="center", fontsize=8)
    ax.set_yticks(
        range(4), ["FT false", "PT false", "FT true", "PT true"] if m == "all" else [""] * 4
    )
    ax.set_xlim(0, 94)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_ylim(-0.45, 3.45)
    ax.set_xlabel("Rate (%)")
    ax.axhline(1.5, color="#dae0e5")
save("allocation")
