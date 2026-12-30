"""Fixed-register stress tests on the two OULAD module partitions."""
import csv
from math import inf
from pathlib import Path

import numpy as np

from disjoint_pools import local, combine
from scaling_check import front
from swap_paths import entry, forward, traceback_path, replay


def budget_bounds(pools, up):
    values = np.array([0])
    for word, capacity in pools:
        extremal = front(word, capacity, up)
        sums = np.add.outer(values, extremal)
        budget = np.add.outer(np.arange(len(values)), np.arange(len(extremal)))
        values = np.full(sum(sums.shape)-1, -1 if up else 10**9)
        (np.maximum if up else np.minimum).at(values, budget.ravel(), sums.ravel())
    return (np.maximum if up else np.minimum).accumulate(values)


def check(pools):
    rows = [local(p) for p in pools]
    initial = [entry(*p) for p in pools]
    total = sum(initial)
    profile = combine(rows)
    lower, upper = (budget_bounds(pools, flag) for flag in (False, True))
    assert lower[0] == upper[0] == total
    for q, cost in profile.items():
        budgets = np.flatnonzero((lower <= q) & (upper >= q))
        assert cost == (int(budgets[0]) if budgets.size else inf)
    return rows, initial, profile, int(lower[-1]), int(upper[-1])


def experiment(term, design):
    sizes = [len(early) for _, _, early, _ in design]
    small, large = sizes.index(min(sizes)), sizes.index(max(sizes))
    caps = [k for _, k, _, _ in design]
    capacity = sum(caps)
    for blend in range(5):
        for core in (0, 25, 50, 75):
            words = []
            for _, k, early, late in design:
                originals = set(early[:k])
                held = set(early[:(3*k+3)//4])
                fixed = set(early[:(core*k+99)//100])
                latest = {v:j for j,v in enumerate(late)}
                survived = [v for v in early if v in latest]
                old = {v:j for j,v in enumerate(survived)}
                assert len(old) == len(late)
                order = sorted(survived, key=lambda v:(4-blend)*old[v]+blend*latest[v])
                words.append(''.join('C' if x in fixed else 'H' if x in held else
                                     'O' if x in originals else 'N' for x in order))
            vacancies = [k-s.count('H')-s.count('C') for k,s in zip(caps,words)]
            for fraction in (-100, -50, 0, 50, 100):
                source, dest = (large,small) if fraction>=0 else (small,large)
                moved = abs(fraction)*vacancies[source]//100
                seats = caps.copy()
                seats[source] -= moved
                seats[dest] += moved
                assert sum(seats)==capacity and all(0<=k<=len(s) for s,k in zip(words,seats))
                pools = list(zip(words,seats))
                rows, initial, profile, low, high = check(pools)
                e = sum(initial)
                for pct in (5,10,15,20,25,30):
                    target = (capacity*pct+50)//100
                    status, cost = 'infeasible', ''
                    if target in profile:
                        d = profile[target]
                        status = 'unreachable' if d==inf else 'current' if not d else 'positive'
                        if d<inf:
                            value, history = forward(rows, initial, target)
                            assert value==d
                            steps = traceback_path(pools, rows, initial, target, value, history)
                            assert len(steps)==d and replay(pools,steps)[-1]==target
                            cost = d
                    yield dict(term=term,blend=blend*25,core=core,transfer=fraction,
                               shift=moved if fraction>=0 else -moved,
                               small=design[small][0],large=design[large][0],
                               K=capacity,held=capacity-sum(vacancies),
                               fixed=sum(s.count('C') for s in words),E=e,share=pct,
                               target=target,lo=min(profile),hi=max(profile),
                               reachable_min=low,reachable_max=high,status=status,
                               swaps=cost,profile_size=len(profile))


def build(source, dest):
    from module_replay import ranking, split_design, save
    from temporal.run import load
    data = load(source)
    results = []
    for term in 'BJ':
        _, design = split_design(*ranking(*data,term))
        results.extend(experiment(term,design))
    save(dest,results)


if __name__=='__main__':
    root = Path(__file__).resolve().parent
    dest = root/'output/ranks/calendar_grid.csv'
    dest.parent.mkdir(exist_ok=True,parents=True)
    build(root/'OULAD',dest)
    with dest.open(newline='') as f, (root/'evidence/calendar_grid.csv').open(newline='') as g:
        assert list(csv.reader(f))==list(csv.reader(g))
    print('Calendar grid matched')
