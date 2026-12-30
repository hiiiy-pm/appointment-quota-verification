"""Certify the quota direction after deleting confirmed departures."""

from collections import Counter
from fractions import Fraction
from itertools import groupby
from math import comb
from enum import Enum


class State(str, Enum):
    CHECK = "check"
    DECIDED = "decided"
    INFEASIBLE = "infeasible"
    TIE_DEPENDENT = "tie-dependent"


def quota_ranges(k, A, U, F, pending_o, pending_n, pending_h, d):
    """All-present counts. Return inclusive common and possible quota intervals."""
    if not (0 <= F <= min(k, A) and 0 <= pending_h <= min(F, pending_o)
            and pending_h >= pending_o - (A - F) and pending_o <= A
            and 0 <= pending_n <= U and d >= 0
            and k <= A + U - min(d, pending_o + pending_n)):
        raise ValueError("Inconsistent counts or too few survivors under the cap")
    common = max(0, k - A + min(d, pending_o)), min(k - F, U - min(d, pending_n))
    possible = max(0, k - A), min(U, k - F + min(d, pending_h))
    return common, possible


def endpoint(pool, k, exits):
    """Newcomer count and exact probability mass at the cutoff under a uniform draw."""
    seats = k - sum(role == "H" and i not in exits for i, (_, role) in enumerate(pool))
    taken = 0
    ranking = (row for i, row in enumerate(pool) if row[1] != "H" and i not in exits)
    for _, group in groupby(ranking, key=lambda row: row[0]):
        labels = Counter(role for _, role in group)
        n, o = labels["N"], labels["O"]
        if seats <= n + o:
            return {taken + j: Fraction(comb(n, j) * comb(o, seats - j), comb(n + o, seats))
                    for j in range(max(0, seats - o), min(n, seats) + 1)}
        taken += n
        seats -= n + o
    if seats:
        raise ValueError("Incomplete ranking")
    return {taken: Fraction(1)}


def bounds(pool, pending, k, d):
    """Use (tier, role) in increasing tier order. H, O, N denote holders, other originals and newcomers."""
    if any(x[0] > y[0] for x, y in zip(pool, pool[1:])):
        raise ValueError("Tiers must be ordered")
    roles = [x[1] for x in pool]
    pending = sorted(set(pending))
    if set(roles) - {"H", "O", "N"} or any(i < 0 or i >= len(pool) for i in pending):
        raise ValueError("Invalid role or pending index")
    holders = [i for i in pending if roles[i] == "H"]
    old = holders + [i for i in pending if roles[i] == "O"]
    new = [i for i in pending if roles[i] == "N"]
    U = roles.count("N")
    common, possible = quota_ranges(k, len(pool) - U, U, roles.count("H"),
                                    len(old), len(new), len(holders), d)
    return common, possible, endpoint(pool, k, set(new[:d])), endpoint(pool, k, set(old[:d]))


def certify(target, intervals, remaining):
    """Return the stopping decision before revealing any tie order."""
    common, possible, lower, upper = intervals
    def tails(law):
        below = sum(p for i, p in law.items() if i < target)
        return below, below + law.get(target, 0)
    return stop(target, common[0] <= target <= common[1], min(lower), max(upper), remaining,
                possible=possible[0] <= target <= possible[1],
                order_only=tails(lower) == tails(upper))


def stop(target, feasible, low, high, remaining, *, possible=True, order_only=False):
    """Return a state and the attainable decisions when no more checks are needed."""
    if remaining < 0 or low > high:
        raise ValueError("Invalid status count or interval")
    if not possible:
        return State.INFEASIBLE, ()
    if not feasible:
        return (State.CHECK if remaining else State.INFEASIBLE), ()
    signs = []
    if low < target:
        signs.append("expand")
    if low <= target <= high:
        signs.append("equal")
    if high > target:
        signs.append("restrict")
    if len(signs) == 1:
        return State.DECIDED, tuple(signs)
    if order_only or not remaining:
        return State.TIE_DEPENDENT, tuple(signs)
    return State.CHECK, ()


def preferred(policy, target, initial, current, feasible):
    """Return 1 to check originals, -1 to check newcomers or 0 for priority."""
    if not feasible or policy in ("random", "screen", "priority"):
        return 0
    if policy in ("original", "newcomer"):
        return 1 if policy == "original" else -1
    if policy not in ("initial", "adaptive"):
        raise ValueError(policy)
    count = current if policy == "adaptive" else initial
    return int(target > count) - int(target < count)


if __name__ == "__main__":
    from itertools import combinations

    # Two originals and two newcomers tied for two seats with no bookings.
    counts = Counter(sum(i >= 2 for i in pair) for pair in combinations(range(4), 2))
    assert counts == {0: 1, 1: 4, 2: 1}
    assert stop(1, True, min(counts), max(counts), 0) == (
        State.TIE_DEPENDENT,
        ("expand", "equal", "restrict"),
    )
    assert stop(1, True, 0, 1, 0) == (State.TIE_DEPENDENT, ("expand", "equal"))
    assert stop(1, True, 1, 2, 0) == (State.TIE_DEPENDENT, ("equal", "restrict"))
    assert stop(1, True, 1, 2, 1) == (State.CHECK, ())
    assert stop(1, False, 0, 0, 1) == (State.CHECK, ())
    assert stop(1, False, 0, 0, 0) == (State.INFEASIBLE, ())
    for e, decision in enumerate(("expand", "equal", "restrict")):
        assert stop(1, True, e, e, 0) == (State.DECIDED, (decision,))
    assert stop(3, True, 0, 2, 4) == (State.DECIDED, ("expand",))
    assert stop(0, True, 1, 2, 4) == (State.DECIDED, ("restrict",))
    assert preferred("initial", 4, 3, 5, True) == 1
    assert preferred("adaptive", 4, 3, 5, True) == -1
    assert preferred("initial", 4, 4, 5, True) == 0
    assert preferred("initial", 4, 3, 5, False) == 0
    tied = [(0, c) for c in "OONN"] + [(1, "O")]
    assert certify(1, bounds(tied, [4], 2, 1), 1)[0] == State.TIE_DEPENDENT
    booked = list(enumerate("HONN"))
    assert certify(2, bounds(booked, [1], 2, 1), 1)[0] == State.INFEASIBLE
    assert certify(2, bounds(booked, [0], 2, 1), 1)[0] == State.CHECK
    assert preferred("original", 1, 2, 2, True) == 1
    assert preferred("newcomer", 1, 0, 0, True) == -1
    print("Eligibility, tie-dependent and fixed-order stopping tests passed.")
