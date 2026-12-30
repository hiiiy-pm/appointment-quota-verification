"""Enumerate common tie orders and every admissible deletion. No study records."""
from itertools import product, permutations, accumulate
from math import comb
from fractions import Fraction
import csv
from pathlib import Path


def check(n):
    cases = tests = 0
    for split in product(range(2), repeat=n-1):
        tier = list(accumulate((0,)+split))
        orders = [p for p in permutations(range(n)) if [tier[i] for i in p] == tier]
        for labels in product('HNO', repeat=n):
            if 'N' not in labels or len(set(labels)) < 2:
                continue
            if any(tier[i] == tier[i+1] and labels[i] > labels[i+1] for i in range(n-1)):
                continue
            originals = sum(1 << i for i,c in enumerate(labels) if c != 'N')
            for k in range(max(1, labels.count('H')), n+1):
                result = {}
                for drop in range(1 << n):
                    if n - drop.bit_count() < k:
                        continue
                    values = []
                    for order in orders:
                        keep = [i for i in order if not (drop >> i) & 1]
                        seats = sorted(keep, key=lambda i: labels[i] != 'H')[:k]
                        values.append(sum(labels[i] == 'N' for i in seats))
                    result[drop] = values
                for mask in result:
                    cases += 1
                    for d in result:
                        if d & ~mask:
                            continue
                        for low, value, high in zip(result[mask & ~originals], result[d], result[mask & originals]):
                            tests += 1
                            assert low <= value <= high
    return cases, tests


def masses(e, size, new, r, target):
    """Exact, mutually exclusive probabilities of expansion, tie and restriction."""
    den = comb(size, r)
    sums = [0,0,0]
    for x in range(max(0,r-size+new), min(r,new)+1):
        index = 0 if x+e < target else 1 if x+e == target else 2
        sums[index] += comb(new,x)*comb(size-new,r-x)
    assert sum(sums) == den
    return tuple(Fraction(num,den) for num in sums)


if __name__ == '__main__':
    counts = [(n,*check(n)) for n in range(2,6)]
    assert sum(c for n,c,t in counts) == 92358
    assert sum(t for n,c,t in counts) == 2351540
    Path('output').mkdir(exist_ok=True)
    with open('output/order_checks.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['n','configurations','ordered_comparisons'])
        w.writerows(counts)
    print('Coupled orders',counts)
    print('October',*[float(x) for x in masses(132,168,139,11,137)])
    print('Spain',float(masses(0,3049,2920,138,110)[0]))

