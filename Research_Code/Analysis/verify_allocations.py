"""Ranked and quota allocation by exhaustive subset selection.
The exhaustive test uses six ranks. The worked example assigns six seats among nine candidates."""
import csv
from itertools import combinations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RULES = ("exact", "min", "max")


def allocate(states, k, target, rule):
    """Fill by effective rank, then select within groups at the required counts."""
    held = tuple(i for i, s in enumerate(states) if s == "H")
    free = tuple(i for i, s in enumerate(states) if s in "NO")
    slots = k - len(held)
    if not 0 <= slots <= len(free):
        return None
    new = [i for i in free if states[i] == "N"]
    old = [i for i in free if states[i] == "O"]
    base = tuple(sorted(held + free[:slots]))
    e = sum(states[i] == "N" for i in base)
    q = {"exact": target, "min": max(target, e), "max": min(target, e)}[rule]
    if not (0 <= q <= len(new) and 0 <= slots - q <= len(old)):
        return None
    return base, tuple(sorted([*held, *new[:q], *old[:slots-q]]))


def exhaustive_check():
    n = 0
    for states in product("NOHD", repeat=6):
        required = {i for i, s in enumerate(states) if s == "H"}
        for k in range(1, 7):
            # Rank-ordered combinations yield the lexicographically first feasible subset.
            feasible = []
            for ids in combinations(range(6), k):
                if required.issubset(ids) and all(states[i] != "D" for i in ids):
                    feasible.append((ids, sum(states[i] == "N" for i in ids)))
            for m, rule in product(range(7), RULES):
                permitted = {"exact": lambda e: e == m, "min": lambda e: e >= m,
                             "max": lambda e: e <= m}[rule]
                chosen = next((ids for ids, e in feasible if permitted(e)), None)
                expected = None if chosen is None else (feasible[0][0], chosen)
                assert allocate(states, k, m, rule) == expected, (states, k, m, rule)
                n += 1
    assert n == 4**6 * 6 * 7 * 3
    print(n, "roster, capacity, target and rule comparisons passed")


def source_rows(name, generate):
    filename = ROOT / name
    if filename.is_file():
        with filename.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
    else:
        yield from generate()


def verify_examples():
    labels = "ABCXYZDEF"
    seen = set()
    from secondary.information import example_allocations
    for row in source_rows("secondary/six_places.csv", example_allocations):
        pair, m = row["held"], int(row["target"])
        states = "".join("H" if x in pair else "N" if x in "XYZ" else "O" for x in labels)
        base, quota = allocate(states, 6, m, "exact")
        e = sum(states[i] == "N" for i in base)
        gain = "".join(sorted(labels[i] for i in quota if i not in base))
        lost = "".join(sorted(labels[i] for i in base if i not in quota))
        assert (e, m - e, gain, lost) == (
            int(row["by_score"]), int(row["shift"]), row["gain"], row["lost"])
        assert (pair, m) not in seen
        seen.add((pair, m))
    assert seen == {("".join(pair), m) for pair in combinations("ABCDEF", 2) for m in range(4)}
    print(len(seen), "six-place allocations and individual list changes verified")


def verify_visits():
    """Recompute expected visits for each study mode from aggregate group sizes."""
    n = 0
    from operations.scenarios import uptake
    for row in source_rows("operations/uptake.csv", uptake):
        k, f0, p, h, total, g = (int(row[key]) for key in ("K", "F", "P", "H", "N", "G"))
        booked = (h, f0 - h)
        offers = (p - h, k - p - f0 + h)
        waiting = (g - p, total - g - k + p)
        rates = (float(row["p_PT"]), float(row["p_FT"]))
        unclaimed = [a * (1 - r) for a, r in zip(offers, rates)]
        if row["rule"] == "none":
            replacement = (0, 0)
        elif row["rule"] == "same_mode":
            assert all(w >= a for w, a in zip(waiting, offers))
            replacement = unclaimed
        else:
            assert row["rule"] == "uniform" and sum(waiting) >= sum(offers)
            replacement = [sum(unclaimed) * w / sum(waiting) for w in waiting]
        show = 1 - float(row["no_show_rate"])
        visits = [show * (b + r * (a + x))
                  for b, r, a, x in zip(booked, rates, offers, replacement)]
        for value, key in zip([*visits, sum(visits)], ("PT_expected", "FT_expected", "expected")):
            assert abs(value - float(row[key])) < 1e-7, (n, key)
        n += 1
    assert n == 2592
    print(n, "expected visit comparisons passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    exhaustive_check()
    verify_examples()
    verify_visits()

