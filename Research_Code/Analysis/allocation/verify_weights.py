"""Check the distance law against direct allocation and enumeration of booked sets."""
from collections import Counter
from itertools import combinations
from math import inf
from quota_profiles import distribution


def decision(order, seats, booked):
    vacancies = seats - len(booked)
    accepted = [person for person in order if person not in booked][:vacancies]
    entrants = sum(person in ('first', 'second') for person in accepted)
    return ('expand', 'tie', 'restrict')[entrants]


def distances(order, seats, registers):
    signs = {b: decision(order, seats, b) for b in registers}
    result = {}
    for booked, start in signs.items():
        # Every lost booking must be replaced once, so set difference gives path length.
        changed = [len(booked - c) for c in registers if signs[c] != start]
        reversed_sign = [len(booked - c) for c in registers if signs[c] not in (start, 'tie')]
        strict = min(reversed_sign, default=inf) if start != 'tie' else None
        result[booked] = start, min(changed, default=inf), strict
    return result


def compare(n, unbooked, below_first, below_second, t, paths, active, rule):
    reference = Counter()
    for booked, key in paths.items():
        doubled = {'uniform': 0, 'active_x2': len(booked & active),
                   'inactive_x2': len(booked - active)}[rule]
        reference[key] += 2 ** doubled
    a1 = len(active & set(range(n - below_first, n)))
    a2 = len(active & set(range(n - below_second, n)))
    observed, total = distribution(n, unbooked, below_first, below_second, t,
                                   len(active), a1, a2, rule)
    assert reference.keys() == observed.keys()
    expected = reference.total()
    assert all(reference[key] * total == observed[key] * expected for key in reference)


def verify(n):
    cases = states = both = 0
    for below_second in range(n + 1):
        for below_first in range(below_second, n + 1):
            order = list(range(n))
            order.insert(n - below_first, 'first')
            order.insert(n - below_second + 1, 'second')
            for unbooked in range(n + 1):
                registers = [frozenset(r) for r in combinations(range(n), n - unbooked)]
                for t in range(unbooked + 1):
                    paths = distances(order, n + 1 - t, registers)
                    possible = {x[0] for x in paths.values()}
                    for active in (set(), set(range(n)), set(range(1, n, 2))):
                        for rule in ('uniform', 'active_x2', 'inactive_x2'):
                            if rule == 'uniform' and active:
                                continue
                            compare(n, unbooked, below_first, below_second, t, paths, active, rule)
                            cases += 1
                            states += len(registers)
                            both += int({'expand', 'restrict'} <= possible)
    return cases, states, both


if __name__ == '__main__':
    rows = [verify(i) for i in range(2, 8)]
    print('Designs, register evaluations, designs with both signs', *map(sum, zip(*rows)))

