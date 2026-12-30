"""Incremental sign of exact-target minus protected-score entry.
Input order is eligible students in strict revised priority (first is best).
Every ID occurs once. All sets and IDs refer to the same fixed snapshot.
"""
from itertools import product

class Monitor:
    def __init__(self, order, originals, capacity, target):
        order = list(order)
        self.rank = {x: i+1 for i,x in enumerate(order)}
        if len(self.rank) != len(order) or not 0 <= target <= capacity <= len(order):
            raise ValueError("check order, target and capacity")
        self.orig = set(originals).intersection(self.rank)
        self.k, self.m = capacity, target
        self.new = [self.rank[x] for x in order if x not in self.orig]
        self.bound = [self.new[j-1] if 0 < j <= len(self.new) else None
                      for j in (target, target+1)]
        self.below = [0,0]
        self.booked = set()

    def update(self, student, confirm):
        if student not in self.orig or (student in self.booked) == confirm:
            raise ValueError("invalid booking event")
        (self.booked.add if confirm else self.booked.remove)(student)
        for i,r in enumerate(self.bound):
            if r is not None and self.rank[student] > r:
                self.below[i] += 1 if confirm else -1
        return self.direction()

    def direction(self):
        if not (self.k-len(self.orig) <= self.m <= min(len(self.new),self.k-len(self.booked))):
            return 'infeasible'
        a,b = self.bound
        if a is not None and a+self.below[0] > self.k:
            return 'expand'
        if b is not None and b+self.below[1] <= self.k:
            return 'restrict'
        return 'tie'

def full(order, original, booked, k, m):
    free = [x for x in order if x not in booked]
    newcomers = [x for x in free if x not in original]
    incumbents = [x for x in free if x in original]
    need = k-m-len(booked)
    if not 0 <= need <= len(incumbents) or len(newcomers) < m:
        return 'infeasible'
    flexible = booked.union(free[:k-len(booked)])
    exact = booked.union(newcomers[:m],incumbents[:need])
    delta = len(exact-original)-len(flexible-original)
    return 'expand' if delta > 0 else 'restrict' if delta < 0 else 'tie'

def audit():
    states = events = 0
    for n in range(1,8):
        order = range(n)
        for labels in product('NOB', repeat=n):
            original = {i for i,c in enumerate(labels) if c != 'N'}
            booked = {i for i,c in enumerate(labels) if c == 'B'}
            for k in range(max(1,len(booked)),n+1):
                for m in range(k+1):
                    model = Monitor(order,original,k,m)
                    for x in booked:
                        model.update(x,True)
                    baseline = full(order,original,booked,k,m)
                    if model.direction() != baseline:
                        raise AssertionError((labels,k,m))
                    states += 1
                    for x in original:
                        if len(booked)==k and x not in booked:
                            continue
                        got = model.update(x,x not in booked)
                        if got != full(order,original,booked^{x},k,m):
                            raise AssertionError((labels,k,m,x))
                        if model.update(x,x in booked) != baseline:
                            raise AssertionError("rollback")
                        events += 1
    print(f"states={states}, single_changes={events}, rollback_checks={events}, mismatches=0")
if __name__ == '__main__':
    audit()
