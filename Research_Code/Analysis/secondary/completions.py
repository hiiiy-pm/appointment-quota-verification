"""Fixed final booking count, protected core, unconstrained choices among candidates."""
from itertools import combinations,permutations
def limits(order,L,H,C,d,k,m):
    assert len(order)==len(set(order)) and H<=L<=set(order) and C<=L-H
    assert 0<=d<=len(C) and len(H)+d<=k<=len(order)
    x=[i for i in order if i not in L]
    assert max(0,k-len(L))<=m<=min(len(x),k-len(H)-d)
    def bounds(j):
        if j==0:return (0,0)
        if j>len(x):return (len(order)+1,)*2
        r=order.index(x[j-1])+1
        below=set(order[r:])
        base=r+len(H&below)
        return base+max(0,d-len(C-below)),base+min(d,len(C&below))
    a,b=bounds(m)
    u,v=bounds(m+1)
    return (b>k,u<=k,a>k,v<=k)
def verify():
    n=0
    for size in (2,3,4):
        order=list(range(6))
        for original in combinations(order,size):
            L=set(original)
            for h in range(size+1):
                for held in combinations(original,h):
                    H=set(held)
                    for c in range(size-h+1):
                        for cand in combinations(L-H,c):
                            C=set(cand)
                            for d in range(c+1):
                                for k in range(max(1,h+d),7):
                                    counts=[]
                                    for sub in combinations(C,d):
                                        B=H|set(sub)
                                        seats=B|set([i for i in order if i not in B][:k-len(B)])
                                        counts.append(len(seats-L))
                                    for m in range(max(0,k-size),min(6-size,k-h-d)+1):
                                        assert limits(order,L,H,C,d,k,m)==(min(counts)<m,max(counts)>m,max(counts)<m,min(counts)>m)
                                        n+=1
    assert limits('ABCXYZDEF',set('ABCDEF'),set(),set('ABCDEF'),2,6,2)==(True,True,False,False)
    return n
if __name__=='__main__':print(verify(),'comparisons passed')
