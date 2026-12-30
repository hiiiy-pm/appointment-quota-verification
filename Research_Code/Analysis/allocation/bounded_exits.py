"""Direct enumeration of register changes, joint bounds and bounded exits."""

import csv
from collections import Counter
from itertools import chain, combinations, permutations, product
from math import inf
from random import Random


def sub(s):
    return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))


def top(n, N, B, k):
    return len(N.intersection(sorted(range(n), key=lambda i: i not in B)[:k]))


def dmin(A, N, H, k, m, j, admit):
    if not 1 <= j <= len(N):
        return inf
    pos = sorted(N)[j - 1]
    x = sum(i > pos for i in H)
    y = sum(i > pos for i in A - H)
    c = pos + 1 + x
    if admit:
        return max(0, c - k) if c - k <= x else inf
    z = max(0, k + 1 - c)
    r = max(0, z - (k - m - len(H)))
    return z + r if z <= y and r <= len(H) - x else inf


d = Counter()
for n in range(1, 8):
    for a in product("ON", repeat=n):
        A = {i for i, c in enumerate(a) if c == "O"}
        N = set(range(n)) - A
        B = [set(x) for x in sub(A)]
        for k in range(1, n + 1):
            counts = {tuple(sorted(h)): top(n, N, h, k) for h in B if len(h) <= k}
            for m in range(max(0, k - len(A)), min(k, len(N)) + 1):
                regs = [(H, counts[tuple(sorted(H))]) for H in B if len(H) <= k - m]
                for H, e in regs:
                    d["initial"] += 1
                    if e != m:
                        d["strict"] += 1
                    reach = lambda cond: min(
                        (len(H.symmetric_difference(Q)) for Q, q in regs if cond(q)), default=inf
                    )
                    for j, admit in [(m, True), (m, False), (m + 1, True), (m + 1, False)]:
                        if 1 <= j <= len(N):
                            val = reach(lambda q: (q >= j) == admit)
                            assert dmin(A, N, H, k, m, j, admit) == val
                            if val == 0:
                                assert admit == (e >= j)
                    if any((q > m) - (q < m) != (e > m) - (e < m) for Q, q in regs):
                        d["change"] += 1
                    if any((q - m) * (e - m) < 0 for Q, q in regs):
                        d["reverse"] += 1
assert (d["initial"], d["strict"], d["change"], d["reverse"]) == (30545, 13304, 16416, 378)
print("P1/3", d)
# Movable holders can be replaced only in equal numbers.
num = strict = 0
for n in range(2, 8):
    for labels in product("NOC", repeat=n):
        N = {i for i, v in enumerate(labels) if v == "N"}
        Z = {i for i, v in enumerate(labels) if v == "O"}
        C = {i for i, v in enumerate(labels) if v == "C"}
        A = len(Z) + len(C)
        for m in range(1, len(N)):
            q0, q1 = sorted(N)[m - 1 : m + 1]
            for u in range(len(Z) + 1):
                free = [set(g) for g in combinations(Z, u)]
                for k in range(A - u + m, A + m + 1):
                    sign = [top(n, N, C | (Z - g), k) - m for g in free]

                    def boundary(g, q, j, up):
                        s = sum(i > q for i in Z)
                        b = sum(i > q for i in g)
                        t = A + j - k
                        lo = max(0, u + s - len(Z))
                        hi = min(u, s)
                        if up:
                            return max(0, t - b) if t <= hi else inf
                        return max(0, b - t + 1) if lo < t else inf

                    for g, x in zip(free, sign):
                        num += 1
                        strict += int(x != 0)
                        for j, q in [(m, q0), (m + 1, q1)]:
                            for up in [True, False]:
                                d = min(
                                    [len(g - h) for h, y in zip(free, sign) if (y + m >= j) == up],
                                    default=inf,
                                )
                                assert d == boundary(g, q, j, up)
assert (num, strict) == (40729, 16498)
print("P4", num, strict)
rng = Random(731902)
count = Counter()
for _ in range(2400):
    n = rng.randint(6, 10)
    names = list(range(n))
    label = list("HON") + rng.choices("HON", k=n - 3)
    rng.shuffle(label)
    N = {i for i in names if label[i] == "N"}
    H = {i for i in names if label[i] == "H"}
    A = set(names) - N
    k = rng.randint(len(H), n - 1)
    U = set(rng.sample(names, rng.randint(1, min(n - k, 5))))
    # Tiers have at most three elements, so every order and every exit can be examined.
    groups = []
    rest = names.copy()
    while rest:
        t = rng.randint(1, 3)
        groups.append(rest[:t])
        rest = rest[t:]
    orders = [
        list(chain.from_iterable(parts))
        for parts in product(*[list(permutations(g)) for g in groups])
    ]

    def entries(D):
        D = set(D)
        return [
            sum(i in N for i in sorted([v for v in p if v not in D], key=lambda i: i not in H)[:k])
            for p in orders
        ]

    lo = entries(U & N)
    hi = entries(U & A)
    allE = set()
    law = {}
    feasible = set(range(k + 1))
    for drop in sub(U):
        values = entries(drop)
        law[frozenset(drop)] = [sum(e <= t for e in values) for t in range(k + 1)]
        for x, y, z in zip(lo, values, hi):
            assert x <= y <= z
        allE.update(values)
        feasible &= {
            len(set(v) & N)
            for v in combinations(set(names) - set(drop), k)
            if H - set(drop) <= set(v)
        }
        count["exit sets"] += 1
        count["coupled orders"] += len(values)
    assert set(range(max(0, k - len(A - U)), min(k - len(H), len(N - U)) + 1)) == feasible
    assert allE == set(range(min(lo), max(hi) + 1))

    # Nonuniform common refinement, supported on the first and last orders.
    def cdf5(x):
        return [4 * int(x[0] <= t) + int(x[-1] <= t) for t in range(k + 1)]

    for D in law:
        assert all(u <= v <= w for u, v, w in zip(cdf5(hi), cdf5(entries(D)), cdf5(lo)))
    for b in range(len(U) + 1):
        left = max(0, k - len(A) + min(b, len(U & A)))
        right = min(k - len(H), len(N) - min(b, len(U & N)))
        actual = set.intersection(
            *[
                set(range(max(0, k - len(A - D)), min(k - len(H - D), len(N - D)) + 1))
                for D in law
                if len(D) <= b
            ]
        )
        assert actual == set(range(left, right + 1))
        # Eligible exits are chosen before the tie key. Group positions 0..n-1
        # give a stable order within each score class. Others in that class are exchangeable.
        worst = law[frozenset(sorted(U & N)[:b])]
        best = law[frozenset(sorted(U & A, key=lambda i: (i not in H, i))[:b])]
        for d, mass in law.items():
            if len(d) <= b:
                assert all(x <= y <= z for x, y, z in zip(best, mass, worst))
        count["exit budgets"] += 1
    count["cases"] += 1
    count["nonempty feasible"] += bool(feasible)
print("Joint bounds", count)
assert (count["exit budgets"], count["exit sets"], count["coupled orders"]) == (7337, 14986, 553206)
with open("output/bound_checks.csv", "w", newline="") as stream:
    csv.writer(stream).writerows([list(count), list(count.values())])
