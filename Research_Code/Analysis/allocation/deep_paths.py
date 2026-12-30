"""Direct enumeration for small pools and a breadth-first oracle for larger pools."""

import csv
from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, product
from random import Random

from disjoint_pools import combine, local
from swap_paths import plan


def count(s, k):
    winners = sorted(range(len(s)), key=lambda i: (s[i] not in "CH", i))[:k]
    return sum(s[i] == "N" for i in winners)


@lru_cache(None)
def oracle(tags, k):
    free = [i for i, x in enumerate(tags) if x in "HO"]
    ref = {i for i, x in enumerate(tags) if x == "H"}
    costs = {}
    for choice in combinations(free, len(ref)):
        ss = "".join(("H" if i in choice else "O") if x in "HO" else x for i, x in enumerate(tags))
        q = count(ss, k)
        costs[q] = min(costs.get(q, 100000), len(ref - set(choice)))
    feasible = {
        sum(tags[i] == "N" for i in chosen)
        for chosen in combinations(range(len(tags)), k)
        if all(i in chosen for i, x in enumerate(tags) if x in "CH")
    }
    return min(feasible), max(feasible), count(tags, k), costs


def reproduce(n, p):
    allpools = []
    for j in range(1, n + 1):
        for t in product("NCHO", repeat=j):
            for k in range(1, j + 1):
                if t.count("H") + t.count("C") > k:
                    continue
                if p == 3 and (k != 2 or not set("HON").issubset(t)):
                    continue
                allpools.append(oracle("".join(t), k))
    records = Counter()
    assert all(max(costs.values()) <= 1 for l, u, e, costs in allpools)
    for bundle in product(allpools, repeat=p):
        L, H, E, C = zip(*bundle)
        possible = {}
        for picks in product(*[list(row.items()) for row in C]):
            totals = sum(q for q, d in picks)
            possible[totals] = min(possible.get(totals, 1000), sum(d for q, d in picks))
        for m in range(sum(L), sum(H) + 1):
            d = possible.get(m, -1)
            if d >= 0:
                assert d == abs(m - sum(E))
            records[d] += 1
    print(
        "original",
        p,
        "pools, local inputs",
        len(allpools),
        "multisets with repetition",
        __import__("math").comb(len(allpools) + p - 1, p),
        "systems",
        len(allpools) ** p,
        "total",
        sum(records.values()),
        "counts(-1=unreachable)",
        dict(sorted(records.items())),
    )
    return records


def graph(pools):
    start = tuple(t for t, k in pools)
    seen = {start}
    ans = {}
    q = deque([(start, 0)])
    while q:
        state, d = q.popleft()
        v = sum(count(s, p[1]) for s, p in zip(state, pools))
        ans.setdefault(v, d)
        for m, tags in enumerate(state):
            for a, b in combinations([i for i, x in enumerate(tags) if x in "HO"], 2):
                if tags[a] == tags[b]:
                    continue
                after = tags[:a] + tags[b] + tags[a + 1 : b] + tags[a] + tags[b + 1 :]
                node = state[:m] + (after,) + state[m + 1 :]
                if node not in seen:
                    seen.add(node)
                    q.append((node, d + 1))
    return ans


def check(bundle):
    oracles = [oracle(*p) for p in bundle]
    expect = graph(bundle)
    start = sum(u[2] for u in oracles)
    full = combine([local(p) for p in bundle])
    assert list(sorted(full)) == list(
        range(sum(o[0] for o in oracles), sum(o[1] for o in oracles) + 1)
    )
    for v in full:
        flag, path = plan(bundle, v)
        if v not in expect:
            assert flag == "unreachable" and full[v] == float("inf")
            stats["unreachable"] += 1
            continue
        cost = expect[v]
        assert flag == "reachable" and len(path) == cost == full[v]
        stats["positive" if cost else "zero"] += 1
        stats["excess"] += int(cost > abs(v - start))
        stats["multi_gain"] += int(abs(v - start) >= 2)
        rows = [list(t) for t, k in bundle]
        for pool, i, j in path:
            u = rows[pool - 1]
            assert u[i - 1] == "H" and u[j - 1] == "O"
            u[i - 1], u[j - 1] = "O", "H"
        assert sum(count(t, p[1]) for t, p in zip(rows, bundle)) == v
        stats["swaps"] += cost
        stats["maxcost"] = max(stats["maxcost"], cost)
    for v in [min(full) - 1, max(full) + 1]:
        assert plan(bundle, v)[0] == "infeasible"
        stats["infeasible"] += 1


a = reproduce(3, 2) + reproduce(4, 3)
print("total", a, "swaps", sum(k * v for k, v in a.items() if k > 0))
rng = Random(296024)
stats = Counter()


def pool():
    x = list(rng.choice(["HHOOONN", "HHHOONN", "HHOONNC", "HHOOONNN", "HHHOOONN", "HHOOONNC"]))
    rng.shuffle(x)
    k = x.count("C") + x.count("H") + rng.choice([1, 2, 3])
    return "".join(x), k


for _ in range(1600):
    check([pool(), pool()])
pairs = stats.copy()
print("new pairs", stats)
stats = Counter()
for _ in range(120):
    check([pool(), pool(), pool()])
print("new triples", stats)


allcases = pairs + stats
assert (allcases["positive"], allcases["excess"], allcases["swaps"]) == (2076, 235, 2729)
assert sum(a.values()) == 722960 and a[0] == 321352 and a[-1] == 283260
with open("output/path_coverage.csv", "w", newline="") as stream:
    out = csv.writer(stream)
    out.writerow(
        [
            "design",
            "unchanged",
            "unreachable",
            "positive",
            "above_gap",
            "swaps",
            "outside",
            "max_length",
        ]
    )
    out.writerow(
        [
            "enumerated",
            a[0],
            a[-1],
            sum(a[j] for j in (1, 2, 3)),
            0,
            sum(a[j] * j for j in (1, 2, 3)),
            0,
            3,
        ]
    )
    for p, x in [(2, pairs), (3, stats)]:
        out.writerow(
            [
                str(p) + " pools",
                *[
                    x[key]
                    for key in (
                        "zero",
                        "unreachable",
                        "positive",
                        "excess",
                        "swaps",
                        "infeasible",
                        "maxcost",
                    )
                ],
            ]
        )
