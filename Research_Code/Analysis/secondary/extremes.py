"""Enumerate the sharp entrant interval for a fixed earlier register and ranking."""
from itertools import permutations,combinations

def limits(order,original,prior,total):
    """Best-ranked remaining originals first maximises entry, worst first minimises it."""
    k=len(original)
    if not (len(order)==len(set(order)) and prior<=original<=set(order) and len(prior)<=total<=k):
        raise ValueError("Expected a strict order, a fixed pool and nested commitments.")
    avail=[x for x in order if x in original-prior]
    def e(seq):
        h=prior|set(seq[:total-len(prior)])
        return len(set([x for x in order if x not in h][:k-total])-original)
    return e(avail[::-1]),e(avail)

def tests():
    count=0
    for order in permutations(range(6)):
        for k in (2,3,4):
            orig=set(range(k))
            def flex(h):
                return len(set([x for x in order if x not in h][:k-len(h)])-orig)
            for f in range(k+1):
                for h in combinations(orig,f):
                    prior=set(h);start=flex(prior)
                    for total in range(f,k+1):
                        truth={flex(prior|set(g)) for g in combinations(orig-prior,total-f)}
                        lo,hi=limits(order,orig,prior,total)
                        assert truth==set(range(lo,hi+1))
                        assert max(0,start-total+f)<=lo<=hi==min(start,k-total)
                        count+=1
    print(count,'fixed ranking, register and count combinations passed')
if __name__=='__main__':tests()
