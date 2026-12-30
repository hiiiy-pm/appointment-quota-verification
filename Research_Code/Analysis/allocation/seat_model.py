"""Independent minimum-change program for a fixed binding quota."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

def build_model(pools, target):
    positions=[]
    # Each occupied seat is the union of a booking and a ranked prefix.
    lo, hi, cost, whole = [], [], [], []
    rr, cc, xx, lower, upper = [], [], [], [], []
    def var(minimum=0, maximum=1, price=0, integer=1):
        lo.append(minimum)
        hi.append(maximum)
        cost.append(price)
        whole.append(integer)
        return len(lo)-1
    def constraint(pairs, a, b):
        for x, v in pairs:
            rr.append(len(lower))
            cc.append(x)
            xx.append(v)
        lower.append(a)
        upper.append(b)
    newcomers = []
    initial = 0
    for tags, k in pools:
        positions.append([])
        booked, chosen, prev = [], [], None
        initial += tags.count('H')
        for rank, tag in enumerate(tags, 1):
            hold = var(int(tag == 'C'), int(tag != 'N'), -int(tag == 'H'))
            positions[-1].append(hold)
            booked.append((hold, 1))
            if rank <= k:
                cutoff = var()
                if prev is not None:
                    constraint([(cutoff, 1), (prev, -1)], -np.inf, 0)
                prev = cutoff
                seat = var(integer=0)
                constraint([(seat, 1), (cutoff, -1)], 0, np.inf)
                constraint([(seat, 1), (hold, -1)], 0, np.inf)
                constraint([(seat, 1), (cutoff, -1), (hold, -1)], -np.inf, 0)
            else:
                seat = hold
            chosen.append((seat, 1))
            if tag == 'N':
                newcomers.append((seat, 1))
        count = tags.count('H') + tags.count('C')
        constraint(booked, count, count)
        constraint(chosen, k, k)
    constraint(newcomers, target, target)
    matrix = coo_matrix((xx, (rr, cc)), shape=(len(lower),len(lo))).tocsc()
    return initial,positions,dict(c=cost,integrality=whole,bounds=Bounds(lo,hi),
                                  constraints=LinearConstraint(matrix,lower,upper))

def seat_cost(pools, target):
    initial,_,model=build_model(pools,target)
    result=milp(**model,options={'mip_rel_gap':0.0})
    if result.status == 2:
        return np.inf
    if not result.success or abs(result.fun-round(result.fun)) > 1e-6:
        raise RuntimeError(result.message)
    return initial + round(result.fun)

