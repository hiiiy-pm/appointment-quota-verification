"""Controlled hiding of known OULAD statuses with frozen day-20 predictors."""

from pathlib import Path
import numpy as np
import pandas as pd
from field_study import uk_inputs, membership, dates, rank, K, follow

OUT = Path("output/joint")


def replay(reg, daily, unknown, term):
    old = "2013" + term
    train = membership(reg, old, None, set(), daily)
    mods = sorted(train.code_module.unique())
    exclude = set(reg.loc[reg.code_presentation == old, "id_student"])
    students = membership(reg, "2014" + term, mods, exclude, daily)
    uncertain = students.reset_index()[K].merge(unknown, on=K).id_student
    early = rank(train, students, reg, 20, mods)[0]
    late = rank(
        follow(reg, daily, train, 41), follow(reg, daily, students, 41), reg, 41, mods
    )[0]
    empirical(term, early, late, set(uncertain))
    students = students.drop(index=uncertain)
    early = early.drop(index=uncertain)
    alt = rank(train, students, reg, 20, [])[0]
    n = len(early)
    k = (n + 9) // 10
    m = (k + 2) // 5
    held = (3 * k + 3) // 4
    order = early.index[:held].append(alt.index[~alt.index.isin(early.index[:held])])
    original = order.isin(early.index[:k])
    module = students.loc[order, "code_module"].to_numpy()
    exits = dates(reg, students).loc[order].between(21, 41).to_numpy()
    truth = int((~original[np.flatnonzero(~exits)[:k]]).sum())
    assert k - original[~exits].sum() <= m <= k - held

    def count(drop):
        return int((~original[np.flatnonzero(~drop)[:k]]).sum())

    for j, design in enumerate(["uniform", "holders", "cutoff", "module"]):
        for trial in range(50):
            rng = np.random.default_rng(
                94600 + 1000 * int(term == "J") + 100 * j + trial
            )
            pool = [
                np.arange(n),
                np.arange(held),
                np.arange(k - 50, k + 50),
                np.flatnonzero(module == mods[trial % len(mods)]),
            ][j]
            masked = rng.choice(pool, 40, replace=False)
            hidden = np.zeros(n, dtype=bool)
            hidden[masked] = True
            known = exits & ~hidden
            base = count(known)
            for policy, sequence in [
                ("random", rng.permutation(masked)),
                ("priority", np.sort(masked)),
            ]:
                unresolved = hidden.copy()
                removed = known.copy()
                stopped = {}
                for step in range(41):
                    low = count(removed | (unresolved & ~original))
                    high = count(removed | (unresolved & original))
                    left = k - original[~(removed | unresolved)].sum()
                    right = min(
                        k - held + removed[:held].sum(),
                        (~original[~(removed | unresolved)]).sum(),
                    )
                    assert low <= truth <= high
                    for label, target in [("fixed", m), ("local", base)]:
                        if label in stopped:
                            continue
                        if left <= target <= right and (
                            low == high or target < low or target > high
                        ):
                            assert np.sign(target - low) == np.sign(target - truth)
                            stopped[label] = step
                            rows.append(
                                [
                                    term,
                                    design,
                                    trial,
                                    policy,
                                    label,
                                    n,
                                    k,
                                    held,
                                    target,
                                    truth,
                                    base,
                                    int(exits[masked].sum()),
                                    step,
                                    int(exits[sequence[:step]].sum()),
                                    int(
                                        np.sign(target - base)
                                        != np.sign(target - truth)
                                    ),
                                ]
                            )
                    if step == 40:
                        assert low == high == truth
                        assert len(stopped) == 2
                        break
                    ix = sequence[step]
                    unresolved[ix] = False
                    removed[ix] = exits[ix]


def empirical(term, early, late, uncertain):
    k = (len(early) + 9) // 10
    original = late.index.isin(early.index[:k])
    held = late.index.isin(early.index[: (3 * k + 3) // 4])
    unknown = late.index.isin(uncertain)
    for precision in [-1, 4, 3, 2, 1]:
        score = late.to_numpy() if precision < 0 else late.to_numpy().round(precision)
        for allowed in [False, True]:
            extremes = []
            for upper in [False, True]:
                removed = unknown & (original == upper)
                second = (
                    (original if upper else ~original)
                    if allowed
                    else np.arange(len(score))
                )
                order = np.lexsort((second, -score, ~held))
                selected = order[~removed[order]][:k]
                extremes.append(int((~original[selected]).sum()))
            bounds.append([term, precision, int(allowed), *extremes])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows, bounds = [], []
    inputs = uk_inputs()
    for term in "BJ":
        replay(*inputs, term)
    pd.DataFrame(
        rows,
        columns="term design trial policy target_type n k held target truth assumed hidden_exits checks found_exits naive_error".split(),
    ).to_csv(OUT / "mask.csv", index=False)
    pd.DataFrame(bounds, columns="term decimals reorder low high".split()).to_csv(
        OUT / "bounds.csv", index=False
    )
    d = pd.read_csv("output/field/directions.csv")
    out = []
    for intake in ("both", "B", "J"):
        for radius in (1, 3, 5, 10, 20, 10000):
            tests = [
                (r.lo == r.hi or t < r.lo or t > r.hi, r.lo < t < r.hi)
                for r in d.itertuples()
                if intake in ("both", r.term)
                for t in range(r.left, r.right + 1)
                if abs(t - r.entrants) <= radius
            ]
            out.append(
                [
                    intake,
                    radius if radius < 10000 else "all",
                    len(tests),
                    sum(x for x, y in tests),
                    sum(y for x, y in tests),
                ]
            )
    pd.DataFrame(
        out, columns=["term", "radius", "targets", "stable", "both_signs"]
    ).to_csv(OUT / "distance.csv", index=False)
