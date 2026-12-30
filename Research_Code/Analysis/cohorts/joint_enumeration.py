"""Enumerate all admissible exit sets, quota allocations and refinements of tied ranks."""

from itertools import product, permutations, combinations
from collections import Counter
import csv
from math import comb
from pathlib import Path


def run(n):
    totals = Counter()
    for cuts in product((0, 1), repeat=n - 1):
        tier = [0]
        for c in cuts:
            tier.append(tier[-1] + c)
        orders = [
            p
            for p in permutations(range(n))
            if all(tier[p[i]] <= tier[p[i + 1]] for i in range(n - 1))
        ]
        for label in product(
            (0, 1, 2), repeat=n
        ):  # newcomer, unbooked original, holder
            # Relabelling people within a tier leaves the outcome unchanged.
            if any(
                tier[i] == tier[i + 1] and label[i] > label[i + 1] for i in range(n - 1)
            ):
                continue
            U = label.count(0)
            A = n - U
            F = label.count(2)
            if not U or not A:
                continue
            O = sum(1 << i for i in range(n) if label[i])
            N = (1 << n) - 1 - O
            H = sum(1 << i for i in range(n) if label[i] == 2)

            def fill(d, order, k):
                holders = (H & ~d).bit_count()
                free = [i for i in order if not (d | H) & (1 << i)]
                return sum(label[i] == 0 for i in free[: k - holders])

            earlyO = sorted(range(n), key=lambda i: (tier[i], label[i] == 0))
            earlyN = sorted(range(n), key=lambda i: (tier[i], label[i] != 0))
            for k in range(max(1, F), n + 1):
                vals = {}
                quota = {}
                for d in range(1 << n):
                    if n - d.bit_count() < k:
                        continue
                    surv = [i for i in range(n) if not (d >> i) & 1]
                    booking = [i for i in surv if label[i] == 2]
                    entry = Counter()
                    for p in orders:
                        selected = (
                            booking
                            + [i for i in p if i in surv and i not in booking][
                                : k - len(booking)
                            ]
                        )
                        entry[sum(label[i] == 0 for i in selected)] += 1
                    free = [i for i in surv if label[i] != 2]
                    vacancies = k - len(booking)
                    if vacancies:
                        cut = tier[free[vacancies - 1]]
                        above = [i for i in free if tier[i] < cut]
                        block = [i for i in free if tier[i] == cut]
                        t = len(block)
                        b = sum(label[i] == 0 for i in block)
                        r = vacancies - len(above)
                        e0 = sum(label[i] == 0 for i in above)
                        for x in range(max(0, r - t + b), min(b, r) + 1):
                            assert entry[e0 + x] * comb(t, r) == len(orders) * comb(
                                b, x
                            ) * comb(t - b, r - x)
                        totals["laws"] += 1
                    else:
                        assert set(entry) == {0}
                    vals[d] = set(entry)
                    quota[d] = {
                        sum(label[i] == 0 for i in chosen)
                        for chosen in combinations(surv, k)
                        if set(booking) <= set(chosen)
                    }
                for mask in vals:
                    ds = [d for d in vals if d & mask == d]
                    actual = set.union(*(vals[d] for d in ds))
                    possible = set.intersection(*(quota[d] for d in ds))
                    lower = fill(mask & N, earlyO, k)
                    upper = fill(mask & O, earlyN, k)
                    left = max(0, k - A + (mask & O).bit_count())
                    right = min(k - F, U - (mask & N).bit_count())
                    assert actual == set(range(lower, upper + 1))
                    assert possible == set(range(left, right + 1))
                    totals["cases"] += 1
                    totals["both"] += int(bool(mask) and len(orders) > 1)
                    totals["both_types_and_booked_ties"] += int(
                        bool(mask & N)
                        and bool(mask & H)
                        and any(
                            tier[i] == tier[i + 1] and not label[i] and label[i + 1]
                            for i in range(n - 1)
                        )
                    )
                    totals["empty_common"] += int(not possible)
    return dict(n=n, **totals)


rows = [run(n) for n in range(2, 6)]
print(rows)
Path("output/joint").mkdir(exist_ok=True, parents=True)
with open("output/joint/enumeration.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[-1]))
    w.writeheader()
    w.writerows(rows)
