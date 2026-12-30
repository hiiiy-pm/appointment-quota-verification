"""Enumeration of capped exits, minimum certificates and four-pool paths.
The three designs share one random stream in this order."""

from collections import Counter
from itertools import combinations, product
from random import Random
from fractions import Fraction
from functools import cache
import csv
from pathlib import Path
import numpy as np
from certificate import oracle
from swap_paths import plan


def powerset(m, q):
    for b in range(q + 1):
        for x in combinations(m, b):
            yield frozenset(x)


def cap(labels, group, k, cap):
    # Lowercase positions have unresolved eligibility.
    N = {i for i, c in enumerate(labels) if c.upper() == "N"}
    H = {i for i, c in enumerate(labels) if c.upper() == "H"}
    U = {i for i, c in enumerate(labels) if c.islower()}
    allnames = set(range(len(labels)))
    O = allnames - N
    # Each rank-optimal subset is equiprobable under the uniform cutoff draw.
    outcomes = {}
    allq = set(range(k + 1))
    for d in powerset(U, cap):
        keep = allnames - d
        choices = [set(t) for t in combinations(keep, k) if H - d <= set(t)]
        allq &= {len(N & t) for t in choices}
        merit = [sum(group[i] for i in c - H) for c in choices]
        m = min(merit)
        occ = [len(N & t) for v, t in zip(merit, choices) if v == m]
        outcomes[d] = [
            Fraction(sum(j <= u for j in occ), len(occ)) for u in range(k + 1)
        ]
        cnt["completions"] += 1
    small = frozenset(sorted(U & N, key=lambda i: (group[i], -i))[:cap])
    big = frozenset(sorted(U & O, key=lambda i: (i not in H, group[i], -i))[:cap])
    for m in range(k + 1):
        values = [p[m] for p in outcomes.values()]
        assert outcomes[small][m] == max(values) and outcomes[big][m] == min(values)
    lower = max(0, k - len(O) + min(cap, len(U & O)))
    upper = min(k - len(H), len(N) - min(cap, len(U & N)))
    assert set(range(lower, upper + 1)) == allq
    cnt["systems"] += 1
    cnt["would_underfill_if_uncapped"] += len(labels) - len(U) < k
    cnt["common_nonempty"] += bool(allq)


rng = Random(170621)
cnt = Counter()
for n in range(4, 10):
    for _ in range(700):
        s = list("hon") + rng.choices("honHON", k=n - 3)
        rng.shuffle(s)
        k = rng.randint(s.count("H") + s.count("h"), n - 1)
        # Only capped completions must have k survivors. Equal scores retain distinct identities.
        q = rng.randint(1, min(sum(c.islower() for c in s), n - k))
        primary = sorted(rng.randrange(rng.choice((1, 2, 3))) for c in s)
        cap(s, primary, k, q)
print("Capped exit tests", dict(cnt))
assert cnt == dict(
    completions=64451,
    systems=4200,
    would_underfill_if_uncapped=3464,
    common_nonempty=1760,
)
# A sufficient certificate intersects every set of hidden replies whose
# reversal would change feasibility or the sign.
count = 0
for _ in range(6500):
    n = rng.randint(6, 11)
    k = rng.randint(1, n - 1)
    h = rng.randint(0, k)
    old = [True] * h + rng.choices([True, False], k=n - h)
    hidden = sorted(rng.sample(range(n), rng.randint(1, min(n - k, 6))))
    leave = [rng.random() < 0.25 for i in range(n)]
    if sum(i not in hidden and not leave[i] for i in range(n)) < k:
        continue

    def sign(removed):
        live = [i for i in range(n) if i not in removed]
        if not any(
            all(i in picks for i in live if i < h)
            and sum(not old[i] for i in picks) == M
            for picks in combinations(live, k)
        ):
            return None
        return np.sign(M - sum(not old[i] for i in live[:k]))

    actual = {i for i in range(n) if leave[i]}
    M = rng.randint(0, k)
    t = sign(actual)
    if t is None:
        continue
    bad = [flip for flip in powerset(hidden, len(hidden)) if sign(actual ^ flip) != t]
    cost = next(
        len(p) for p in powerset(hidden, len(hidden)) if all(p & d for d in bad)
    )
    assert cost == oracle(np.array(old), h, k, np.array(leave), hidden, M)
    count += 1
print("Offline certificate checks", count)
assert count == 2323


# C denotes a booking that cannot be exchanged.
@cache
def costs(tags, k):
    n = len(tags)

    def direct(t):
        return "".join(a for a in t if a in "NO")[
            : k - t.count("H") - t.count("C")
        ].count("N")

    ans = {}
    bound = {
        sum(tags[i] == "N" for i in choices)
        for choices in combinations(range(n), k)
        if all(i in choices for i, c in enumerate(tags) if c in "HC")
    }
    slots = [i for i, c in enumerate(tags) if c in "HO"]
    for holders in combinations(slots, tags.count("H")):
        seq = list(tags)
        for i in slots:
            seq[i] = "H" if i in holders else "O"
        new = direct(seq)
        ans[new] = min(ans.get(new, 999), sum(tags[i] != "H" for i in holders))
    return ans, bound, direct(tags)


stat = Counter()
for _ in range(240):
    pools = []
    for j in range(4):
        x = list(
            rng.choice(["HHOOONN", "HHOOONNN", "HHHOOONN", "CHHOOONN", "CHOOONNN"])
        )
        rng.shuffle(x)
        pools.append(("".join(x), rng.randint(x.count("H") + x.count("C"), len(x))))
    c, bd, e = zip(*[costs(*p) for p in pools])
    oracle_totals = {}
    for values in product(*[list(d) for d in c]):
        z = sum(values)
        oracle_totals[z] = min(
            oracle_totals.get(z, 999), sum(d[x] for d, x in zip(c, values))
        )
    for m in {sum(t) for t in product(*bd)}:
        label, w = plan(pools, m)
        if m not in oracle_totals:
            assert label == "unreachable"
            stat["unreachable"] += 1
            continue
        assert label == "reachable" and len(w) == oracle_totals[m]
        people = [list(p[0]) for p in pools]
        for j, f, t in w:
            a = people[j - 1]
            assert a[f - 1] == "H" and a[t - 1] == "O"
            a[f - 1], a[t - 1] = "O", "H"
        assert sum(costs("".join(a), k)[2] for a, (_, k) in zip(people, pools)) == m
        stat["positive" if w else "initial"] += 1
        stat["abovegap"] += len(w) > abs(m - sum(e))
        stat["swaps"] += len(w)
print("Four-pool tests", dict(stat))


assert stat == dict(initial=240, unreachable=808, positive=313, abovegap=32, swaps=430)
out = Path("output")
out.mkdir(exist_ok=True)
with (out / "supplement_checks.csv").open("w", newline="", encoding="utf-8") as f:
    rows = csv.writer(f)
    rows.writerow(["test", "quantity", "value"])
    for key, metrics in [
        ("cap", cnt),
        ("certificate", {"feasible_tests": count}),
        ("four_pools", stat),
    ]:
        for measure, n in metrics.items():
            rows.writerow([key, measure, n])
