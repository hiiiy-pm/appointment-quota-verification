"""Conditional newcomer counts with fixed and renewed secondary priorities."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

out = Path("output/joint")
out.mkdir(parents=True, exist_ok=True)
frozen = pd.read_csv("output/field/tie_keys.csv").set_index(["year", "seed", "mode"])
keys = [
    "pft_events",
    "pft_days_logged",
    "pft_assignment_submissions",
    "pft_test_submissions",
]
X = {}
student = {}
y = {}
observed = {}
tallies = []
results = []
diagnostics = []
for yr in [2018, 2021, 2022]:
    cols = [f"{k}_{yr}_{i}" for k in keys for i in range(9, 13)]
    base = Path("historical/data" if yr == 2018 else "data")
    z = pd.read_csv(
        base / f"dataset_{yr}_hash.zip",
        sep=";",
        encoding="latin1",
        decimal=",",
        usecols=["dni_hash", "baja_fecha", *cols],
    )
    first = pd.to_datetime(z.baja_fecha).groupby(z.dni_hash).min()
    student[yr] = first.index
    for k in keys:
        c = [f"{k}_{yr}_{i}" for i in range(9, 13)]
        tallies.append([yr, k, len(z), *z[c].count()])
    for mo in [10, 12]:
        g = pd.DataFrame(
            {
                k: z[[f"{k}_{yr}_{i}" for i in range(9, mo + 1)]].sum(axis=1)
                for k in keys
            }
        )
        d = np.log1p(g.groupby(z.dni_hash).sum())
        d = d[~first.le(f"{yr}-{mo}-31")]
        X[yr, mo] = d
        seen = (
            z[[f"{k}_{yr}_{i}" for k in keys for i in range(9, mo + 1)]]
            .notna()
            .any(axis=1)
            .groupby(z.dni_hash)
            .any()
        )
        observed[yr, mo] = seen.loc[d.index]
        y[yr, mo] = (
            first.between(f"{yr + 1}-01-01", f"{yr + 1}-03-31").loc[d.index].astype(int)
        )
pd.DataFrame(
    tallies, columns=["year", "field", "enrolments", "Sep", "Oct", "Nov", "Dec"]
).to_csv(out / "coverage.csv", index=False)


def trials(source, test, design, decimals=-1):
    scores = []
    for month in (10, 12):
        train, frame = X[source, month], X[test, month]
        exclude = (
            student[source]
            if design in ("reference", "positive")
            else student[2018].union(student[2021])
        )
        frame = frame[~frame.index.isin(exclude)]
        if design == "positive":
            frame = frame[X[test, 10].loc[frame.index, "pft_events"] > 0]
        if design == "events":
            train, frame = train[["pft_events"]], frame[["pft_events"]]
        scale = StandardScaler().fit(train)
        fit = LogisticRegression(max_iter=2000).fit(
            scale.transform(train), y[source, month]
        )
        p = pd.Series(
            fit.predict_proba(scale.transform(frame))[:, 1], index=frame.index
        )
        scores.append(p)
        group = p.index[p.eq(p.nlargest((len(p) + 9) // 10).iloc[-1])]
        diagnostics.append(
            [
                source,
                test,
                design,
                decimals,
                month,
                len(frame),
                len(group),
                (~observed[test, month].loc[group]).sum(),
                *np.pad(fit.coef_[0], (0, 4 - len(fit.coef_[0]))),
            ]
        )
    initial, updated = scores
    k = (len(initial) + 9) // 10
    m = (k + 2) // 5
    idx = initial.index.get_indexer(updated.index)
    assert min(idx) >= 0
    second = updated.to_numpy()
    if decimals >= 0:
        second = second.round(decimals)
    first = initial.to_numpy()
    first_group = first[idx] == np.sort(first)[-k]
    for seed in range(100):
        rng = np.random.default_rng(70100 + seed)
        key = rng.permutation(len(initial))
        start = np.lexsort((key, -first))
        original = np.isin(idx, start[:k])
        held = np.isin(idx, start[: (3 * k + 3) // 4])
        slots = k - held.sum()
        assert k - original.sum() <= m <= min(slots, len(updated) - original.sum())
        cutoff = np.sort(second[~held])[-slots]
        higher = (second > cutoff) & ~held
        tie = (second == cutoff) & ~held
        e0 = (higher & ~original).sum()
        r = slots - higher.sum()
        size = tie.sum()
        new = (tie & ~original).sum()
        counts = []
        for mode, t in [
            ("shared", key[idx]),
            ("renewed", rng.permutation(len(updated))),
        ]:
            seq = np.lexsort((t, -second))
            entry = int((~original[seq[~held[seq]][:slots]]).sum())
            if design == "reference":
                assert entry == frozen.loc[(test, seed, mode), "entrants"]
            counts.append(entry)
        low = e0 + max(0, r - size + new)
        high = e0 + min(r, new)
        assert low <= min(counts) <= max(counts) <= high
        lt = hypergeom.cdf(m - e0 - 1, size, new, r)
        eq = hypergeom.pmf(m - e0, size, new, r)
        gt = hypergeom.sf(m - e0, size, new, r)
        assert abs(lt + eq + gt - 1) < 1e-10
        flip = gt if counts[0] < m else lt if counts[0] > m else 0.0
        results.append(
            [
                source,
                test,
                design,
                decimals,
                seed,
                k,
                m,
                held.sum(),
                *counts,
                e0,
                r,
                size,
                new,
                int((~observed[test, 12].loc[updated.index[tie]]).sum()),
                (tie & first_group).sum(),
                low,
                high,
                e0 + r * new / size,
                lt,
                eq,
                gt,
                flip,
            ]
        )


for year in (2021, 2022):
    for design in ("reference", "positive"):
        trials(2018, year, design)
for source in (2018, 2021):
    trials(source, 2022, "events")
for precision in (-1, 5, 4, 3, 2, 1, 0):
    trials(2021, 2022, "full", precision)
pd.DataFrame(
    diagnostics,
    columns=[
        "fit",
        "test",
        "design",
        "decimals",
        "month",
        "rows",
        "cut_tie",
        "no_observed",
        *keys,
    ],
).to_csv(out / "models.csv", index=False, float_format="%.14g")
cols = "fit test design decimals seed k m held shared renewed strict take tie outsiders missing overlap low high mean p_less p_equal p_more p_flip".split()
pd.DataFrame(results, columns=cols).to_csv(
    out / "lotteries.csv", index=False, float_format="%.14g"
)
