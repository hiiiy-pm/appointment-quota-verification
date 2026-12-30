"""Minimum unit-cost certificate for a fixed order and unrestricted binary completions.
Requires a feasible realised target and at least k survivors in every completion."""

from itertools import combinations, product

import numpy as np


def oracle(old, h, k, leave, hidden, M):
    hidden = np.asarray(hidden, dtype=int)
    known = np.ones(old.size, dtype=bool)
    known[hidden] = False
    truth = ~leave
    assert known[truth].sum() >= k
    E = int((~old[np.flatnonzero(truth)[:k]]).sum())
    reqO = max(0, k - M - int((known & old & truth).sum()))
    reqN = max(0, M - int((known & ~old & truth).sum()))
    reqH = max(0, h - k + M - int((known[:h] & leave[:h]).sum()))

    # Worst case for a lower bound on group G has every unrevealed G out,
    # every unrevealed other in. A certificate for >=b of G has a prefix
    # with >=b confirmed G and <=k-b possible others. All replies improving
    # this side are G-stays or other-leavers. Opposite side uses disjoint replies.
    def prove(G, b, stay, release):
        if b == 0:
            return stay + release
        actual_g = np.cumsum(G & truth)
        valid = (actual_g >= b) & (np.cumsum(~G & truth) <= k - b)
        sure = np.cumsum(G & truth & known)[valid]
        possible = np.cumsum(~G & (~known | truth))[valid]
        # For G=new, checked old-leavers can simultaneously meet booking
        # feasibility because all holders are first in the effective order.
        return int((np.maximum(stay, b - sure) + np.maximum(release, possible - (k - b))).min())

    a = prove(old, k - M + int(E < M), reqO, 0) if E <= M else reqO
    b = prove(~old, M + int(E > M), reqN, reqH) if E >= M else reqN + reqH
    return a + b


def brute(n):
    cases = 0
    for h in range(n + 1):
        for tail in product([True, False], repeat=n - h):
            old = np.array([True] * h + list(tail), bool)
            for truth in product([False, True], repeat=n):
                leave = np.array(truth, bool)
                for k in range(max(1, h), n + 1):
                    for M in range(k + 1):

                        def sign(d):
                            if (
                                (~d & old).sum() < k - M
                                or (~d & ~old).sum() < M
                                or (~d[:h]).sum() > k - M
                            ):
                                return None
                            return np.sign(M - int((~old[np.flatnonzero(~d)[:k]]).sum()))

                        S = sign(leave)
                        if S is None:
                            continue
                        for cnt in range(1, n - k + 1):
                            for hidden in combinations(range(n), cnt):
                                if (~leave).sum() - sum(not leave[i] for i in hidden) < k:
                                    continue
                                bad = []
                                for z in range(1, 1 << cnt):
                                    d = leave.copy()
                                    for i, j in enumerate(hidden):
                                        if z & (1 << i):
                                            d[j] = not d[j]
                                    if sign(d) != S:
                                        bad.append(z)
                                expected = min(
                                    z.bit_count()
                                    for z in range(1 << cnt)
                                    if all(z & y for y in bad)
                                )
                                observed = oracle(old, h, k, leave, hidden, M)
                                assert expected == observed, (
                                    old,
                                    h,
                                    k,
                                    leave,
                                    hidden,
                                    M,
                                    expected,
                                    observed,
                                )
                                cases += 1
    return cases


if __name__ == "__main__":
    import csv

    counts = [(n, brute(n)) for n in range(2, 6)]
    assert sum(v for n, v in counts) == 104650
    print("Exhaustive certificate tests", counts)
    with open("output/certificates.csv", "w", newline="") as f:
        csv.writer(f).writerows([["size", "cases"], *counts])
