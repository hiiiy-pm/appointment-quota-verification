"""Compute paired mask costs and the capped October endpoint from the UCI archive."""

import os

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import math
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from certificate import oracle
from stopping import State, preferred, stop
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

arc = zipfile.ZipFile("OULAD/OULAD.zip")
dest = Path("output/frontier")
dest.mkdir(exist_ok=True, parents=True)


def raw(k, **kw):
    (name,) = [
        s for s in arc.namelist() if Path(s).name == k + ".csv" and "__MACOSX" not in s
    ]
    return pd.read_csv(arc.open(name), na_values="?", **kw)


key = ["code_module", "code_presentation", "id_student"]
reg = raw("studentRegistration")
I = raw("studentInfo", usecols=key + ["final_result"])
r = reg.merge(I, on=key, validate="one_to_one")
assert len(reg) == len(r) == len(I)
r["unk"] = r.final_result.eq("Withdrawn") & r.date_unregistration.isna()
print(
    "Registrations, undated withdrawals, missing registration dates",
    len(r),
    r.unk.sum(),
    r.date_registration.isna().sum(),
)
click = []
for x in raw("studentVle", usecols=key + ["date", "sum_click"], chunksize=400000):
    x = x[(x.date >= 0) & (x.date <= 41) & (x.sum_click > 0)]
    click.append(x.groupby(key + ["date"]).sum_click.sum())
act = pd.concat(click).groupby(level=[0, 1, 2, 3]).sum().reset_index()


def initial(term, old=None, mods=None):
    x = r[
        (r.code_presentation == term)
        & (r.date_registration <= 20)
        & (r.date_unregistration.fillna(1000) > 20)
    ]
    if old:
        x = x[
            ~x.id_student.isin(r.loc[r.code_presentation == old, "id_student"])
            & x.code_module.isin(mods)
        ]
    return (
        x.sort_values(["id_student", "code_module"])
        .drop_duplicates("id_student")
        .set_index("id_student")
    )


def predictors(T, d, mods):
    z = T[T.date_unregistration.fillna(1000) > d].copy()
    a = z.reset_index()[key + ["date_registration"]].merge(act, on=key)
    a = a[a.date.between(a.date_registration, d)].copy()
    a["recent"] = a.sum_click * (a.date > d - 7)
    q = a.groupby("id_student").agg(
        total=("sum_click", "sum"),
        days=("date", "nunique"),
        week=("recent", "sum"),
        last=("date", "max"),
    )
    v = z[["date_registration"]].join(q)
    v["last"] = d - v["last"].fillna(-1)
    for m in mods:
        v[m] = z.code_module.eq(m).astype(int)
    return v.fillna(0), z.date_unregistration.between(d + 1, 120).astype(int)


def rank(A, B, d, mods):
    x, y = predictors(A, d, mods)
    a, b = predictors(B, d, mods)
    scale = StandardScaler().fit(x)
    model = LogisticRegression(max_iter=2000).fit(scale.transform(x), y)
    p = model.predict_proba(scale.transform(a))[:, 1]
    t = np.random.default_rng(2600 + d).permutation(len(p))
    ii = np.lexsort((t, -p))
    print("Ranking", d, len(mods), len(b), round(roc_auc_score(b, p), 6))
    return pd.Series(p[ii], index=a.index[ii])


costs = []
policies = ("random", "screen", "priority", "initial", "adaptive", "original", "newcomer")
offsets = (-5, -3, -1, 0, 1, 3, 5)
shares = (10, 12, 13, 14, 15, 22, 24, 25, 26, 27, 28, 30)


def effort(T, B, early, alt, mods, seed_offset):
    n = len(early)
    k = math.ceil(n / 10)
    h = math.ceil(k * 0.75)
    priority = early.index[:h].append(alt.index.difference(early.index[:h], sort=False))
    old = priority.isin(early.index[:k])
    leave = B.loc[priority, "date_unregistration"].between(21, 41).to_numpy()
    modules = B.loc[priority, "code_module"].to_numpy()
    true = int((~old[np.where(~leave)[0][:k]]).sum())
    day20 = int((~old[:k]).sum())
    feasible_min = max(0, k - int((old & ~leave).sum()))
    feasible_max = min(k - h + int(leave[:h].sum()), int((~old & ~leave).sum()))
    print("mask study", T, n, k, h, true, feasible_min, feasible_max)
    for j, design in enumerate(["uniform", "holders", "cutoff", "module"]):
        for trial in range(50):
            rng = np.random.default_rng(
                94600 + 1000 * int(T == "J") + 100 * j + trial + seed_offset
            )
            pool = [
                np.arange(n),
                np.arange(h),
                np.arange(k - 50, k + 50),
                np.where(modules == mods[trial % len(mods)])[0],
            ][j]
            hidden = rng.choice(pool, 40, replace=False)
            rand = hidden[rng.permutation(40)]
            orig = hidden[old[hidden]]
            new = hidden[~old[hidden]]
            known = ~leave
            known[hidden] = False
            # Only the first k confirmed survivors and the 40 unresolved ones
            # can affect entry, once quota feasibility holds.
            definite = np.flatnonzero(known)
            base = (
                int(old[known].sum()),
                int((~old[known]).sum()),
                int(known[:h].sum()),
            )

            @lru_cache(None)
            def summary(past):
                y = np.array([v for v in past if not leave[v]], dtype=int)
                conf = np.sort(np.r_[definite[:k], y])[:k]
                rem_o = [v for v in orig if v not in past]
                rem_n = [v for v in new if v not in past]
                feasibleL = max(0, k - base[0] - int(old[y].sum()))
                feasibleR = min(
                    k - base[2] - sum(v < h for v in y) - sum(v < h for v in rem_o),
                    base[1] + int((~old[y]).sum()),
                )

                def fill(optional):
                    cand = np.sort(
                        np.concatenate((conf, np.asarray(optional, dtype=int)))
                    )[:k]
                    return int((~old[cand]).sum())

                return (
                    feasibleL,
                    feasibleR,
                    fill(rem_o),
                    fill(rem_n),
                    fill(rem_o + rem_n),
                    conf[-1],
                )

            lower, upper, least, most, m0, _ = summary(frozenset())

            def test(method, target):
                past = frozenset()
                for step in range(41):
                    L, R, l, u, e, lim = summary(past)
                    ok = L <= target <= R
                    assert l <= true <= u
                    state, signs = stop(target, ok, l, u, len(hidden) - step)
                    if state == State.DECIDED:
                        assert signs == (
                            (
                                "expand"
                                if true < target
                                else "restrict"
                                if true > target
                                else "equal"
                            ),
                        )
                        return step
                    assert state == State.CHECK and step < len(hidden)

                    order = rand if method in ("random", "screen") else sorted(hidden)
                    cand = [
                        v
                        for v in order
                        if v not in past and (method == "random" or not ok or v <= lim)
                    ]
                    group = preferred(method, target, m0, e, ok)
                    if group:
                        cand.sort(key=lambda v: old[v] != (group > 0))
                    assert cand

                    past = past | {cand[0]}
                raise RuntimeError

            targets = {"fixed": round(k / 5), **{str(i): m0 + i for i in offsets},
                       "no_exit": day20, "no_exit+1": day20 + 1, "no_exit-1": day20 - 1,
                       **{f"pct{i}": round(k * i / 100) for i in shares}}
            for gap, target in targets.items():
                if not feasible_min <= target <= feasible_max:
                    assert gap == "pct30"
                    continue
                c = oracle(old, h, k, leave, hidden, target)
                checks = [test(method, target) for method in policies]
                assert min(checks) >= c
                costs.append([seed_offset, T, design, trial, gap, *checks, c,
                              int(true == target), m0, day20, true, target, feasible_max,
                              lower, upper, least, most])
            summary.cache_clear()


for T in "BJ":
    train = initial("2013" + T)
    mods = sorted(train.code_module.unique())
    test = initial("2014" + T, "2013" + T, mods)
    a = rank(train, test, 20, mods)
    b = rank(train, test, 41, mods)
    U = set(test[test.unk].index)
    k = math.ceil(len(a) / 10)
    orig = set(a.index[:k])
    H = set(a.index[: math.ceil(k * 0.75)]) & set(b.index)
    top = set(b.index[:k])
    offer = H | set(b[~b.index.isin(H)].index[: k - len(H)])
    g = len((top - offer) & orig)
    print(
        T,
        "K,H,lost,e0,restored,g,entry,quota",
        k,
        len(H),
        len(orig - set(b.index)),
        len(top - orig),
        len(H - top),
        g,
        len(offer - orig),
        round(k / 5),
    )
    m = round(k / 5)
    if T == "J":
        scores = b[~b.index.isin(H)].round(2)
        unknown = scores[scores.index.isin(U - orig)]
        cut = scores.iloc[k - len(H) - 1]
        assert (
            len(U),
            len(U & orig),
            len(U & H),
            sum(unknown > cut),
            sum(unknown == cut),
        ) == (
            58,
            39,
            35,
            7,
            0,
        )
        rows = []
        for budget in range(len(U) + 1):
            remove = unknown.index[:budget]
            s = scores.drop(index=remove)
            v = k - len(H)
            boundary = s.iloc[v - 1]
            t = int(sum(s == boundary))
            c = len(set(s[s > boundary].index) - orig)
            slots = v - int(sum(s > boundary))
            w = len(set(s[s == boundary].index) - orig)
            j = min(budget, 7)
            assert (c, t, w, slots) == (139 - j, 168, 139, 4 + j)
            hits = sum(
                math.comb(w, i) * math.comb(t - w, slots - i)
                for i in range(max(0, m - c))
            )
            total = math.comb(t, slots)
            rows.append(
                [budget, len(remove), j, c, t, w, slots, hits, total, hits / total]
            )
        pd.DataFrame(
            rows,
            columns=[
                "cap",
                "removed_new",
                "above_cut",
                "certain_new",
                "tied",
                "tied_new",
                "draws",
                "favourable",
                "total",
                "upper",
            ],
        ).to_csv(dest / "exit_caps.csv", index=False)
    retained = test[~test.unk]
    alt = rank(train, retained, 20, [])
    earlier = a.drop(index=list(U))
    for delta in (0, 500000, 1000000, 1500000):
        effort(T, test, earlier, alt, mods, delta)
keys = ["term", "design", "trial", "offset"]
obs = pd.DataFrame(
    costs,
    columns=["seed_offset", *keys, *policies, "oracle", "equal",
             "m0", "day20", "truth", "target", "max_quota",
             "common_low", "common_high", "entry_low", "entry_high"],
)
original = pd.read_csv("output/joint/checks.csv").pivot(
    index=keys, columns="policy", values="checks"
)
local = obs[obs.offset.isin(["fixed", *map(str, offsets)])]
baseline = local.query("seed_offset==0").set_index(keys)
assert not original.index.duplicated().any() and len(original) == len(baseline) == 3200
for p in original:
    assert (baseline[p] == original[p].reindex(baseline.index)).all()
assert len(local) == 12800 and len(obs) == 35200
print("Paired decisions", len(obs), "with", len(policies), "orders per decision.")
obs.to_csv(dest / "checks.csv", index=False)
