"""Check the stopping test against all admissible departures and within-tier orders."""
import csv
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path

from stopping import State, bounds, certify


@lru_cache(maxsize=None)
def orders(roles, split):
    tiers = [tuple(i for i in part if roles[i] != "H")
             for part in (range(split), range(split, len(roles)))]
    holders = tuple(i for i, role in enumerate(roles) if role == "H")
    return tuple(holders + a + b for a, b in product(*(permutations(g) for g in tiers)))


@lru_cache(maxsize=60000)
def observations(roles, split, k, exits):
    live = [role for i, role in enumerate(roles) if i not in exits]
    feasible = frozenset(m for m in range(k + 1)
                         if live.count("N") >= m and live.count("H") <= k - m <= len(live) - live.count("N"))
    counts = []
    for seq in orders(roles, split):
        selected = [i for i in seq if i not in exits][:k]
        assert len(selected) == k
        counts.append(sum(roles[i] == "N" for i in selected))
    return feasible, tuple(counts)


def check(n):
    stats = Counter()
    for split in range(n + 1):
        for roles in product("HON", repeat=n):
            if not 0 < roles.count("N") < n:
                continue
            pool = [(int(i >= split), role) for i, role in enumerate(roles)]
            for bits in range(1, 1 << n):
                hidden = [i for i in range(n) if (bits >> i) & 1]
                for k in range(max(1, roles.count("H")), n + 1):
                    common, possible, counts = set(range(k + 1)), set(), set()
                    for d in range(1 + min(len(hidden), n - k)):
                        for exits in combinations(hidden, d):
                            feasible, realised = observations(roles, split, k, exits)
                            common.intersection_update(feasible)
                            possible.update(feasible)
                            counts.add(realised)
                        result = bounds(pool, hidden, k, d)
                        joint, some, low, high = result
                        assert common == set(range(joint[0], joint[1] + 1))
                        assert possible == set(range(some[0], some[1] + 1))
                        attained = set().union(*counts)
                        assert attained == set(range(min(low), max(high) + 1))
                        stats["states"] += 1
                        stats["common"] += len(common)
                        stats["possible"] += len(possible)
                        for m in range(k + 1):
                            state, signs = certify(m, result, len(hidden))
                            if m not in possible:
                                expect = State.INFEASIBLE
                            elif m not in common:
                                expect = State.CHECK
                            else:
                                outcomes = {tuple("expand" if e < m else "restrict" if e > m
                                                  else "equal" for e in row) for row in counts}
                                if len(outcomes) > 1:
                                    expect = State.CHECK
                                else:
                                    fixed = set(next(iter(outcomes)))
                                    expect = State.DECIDED if len(fixed) == 1 else State.TIE_DEPENDENT
                                    assert fixed == set(signs)
                            assert state == expect, (pool, hidden, k, d, m, result)
                            stats[state.value] += 1
    return stats


if __name__ == "__main__":
    totals = Counter()
    path = Path("output/stopping.csv")
    path.parent.mkdir(exist_ok=True)
    columns = ["states", "common", "possible", "check", "decided", "infeasible", "tie-dependent"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["n", *columns])
        for n in range(2, 6):
            result = check(n)
            writer.writerow([n, *(result[c] for c in columns)])
            totals.update(result)
    assert [totals[c] for c in columns[:3]] == [442980, 513146, 838924]
    assert sum(totals[c] for c in columns[3:]) == 1650192
    print("Stopping decisions", dict(totals))
