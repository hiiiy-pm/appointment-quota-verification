"""Threshold test for the direction of an exact entrant target."""
from itertools import combinations,permutations

def effective_ranks(order,original,booked):
    """One-based ranks among all eligible students, with prior bookings protected."""
    return [r+len(booked-set(order[:r])) for r,s in enumerate(order,1) if s not in original]

def direction(effective,k,m):
    if m>0 and effective[m-1]>k:return 1
    if m<len(effective) and effective[m]<=k:return -1
    return 0

def verify():
    n=0
    for order in permutations(range(6)):
        for k in (2,3,4):
            L=set(range(k))
            for f in range(k+1):
                for b in combinations(L,f):
                    H=set(b)
                    ranked=[s for s in order if s not in H][:k-f]
                    e=len(set(ranked)-L)
                    scores=effective_ranks(order,L,H)
                    assert e==sum(x<=k for x in scores)
                    for m in range(min(k-f,6-k)+1):
                        assert direction(scores,k,m)==(m>e)-(m<e)
                        n+=1
    for h,e in [('AB',3),('AE',2),('EF',1)]:
        s=effective_ranks('ABCXYZDEF',set('ABCDEF'),set(h))
        assert sum(x<=6 for x in s)==e and direction(s,6,2)==2-e
    return n
if __name__=='__main__':print(verify(),'synthetic threshold comparisons passed')
