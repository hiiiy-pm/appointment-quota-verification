"""Toggle distances between feasible registers."""
from itertools import product,combinations
from math import inf
from collections import Counter
from boundary_check import full
from sessions import methods

def distances(o,a,h,k,m):
    n=[x for x in o if x not in a]
    if not 0<=m<=len(n) or not len(h)<=k-m<=len(a):raise ValueError
    rank={x:i for i,x in enumerate(o,1)}
    def cross(j,admit):
        if j==0:return 0 if admit else inf
        if j>len(n):return inf if admit else 0
        r=rank[n[j-1]]
        b=sum(rank[x]>r for x in h)
        if admit:
            x=max(0,r+b-k)
            return x if x<=b else inf
        y=max(0,k+1-r-b)
        available=sum(rank[x]>r for x in a-h)
        z=max(0,y-(k-m-len(h)))
        return y+z if y<=available and z<=len(h)-b else inf
    if cross(m,True)>0:return cross(m,True),cross(m+1,True)
    if cross(m+1,True)==0:return cross(m+1,False),cross(m,False)
    return min(cross(m,False),cross(m+1,True)),None

def audit():
    count=Counter()
    for size in range(1,8):
        o=list(range(size))
        for mask in product((0,1),repeat=size):
            a={x for x in o if mask[x]}
            for k in range(1,size+1):
                for m in range(max(0,k-len(a)),min(k,size-len(a))+1):
                    states=[(set(q),full(o,a,set(q),k,m)) for f in range(k-m+1) for q in combinations(sorted(a),f)]
                    for h,d in states:
                        u,v=distances(o,a,h,k,m)
                        if u!=min((len(h^q) for q,e in states if e!=d),default=inf):raise AssertionError
                        count['states']+=1
                        count['unreachable' if u==inf else 'finite']+=1
                        if d!='tie':
                            if v!=min((len(h^q) for q,e in states if e not in ('tie',d)),default=inf):raise AssertionError
                            count['strict_cases']+=1
                            count['strict_finite']+=v<inf
                        for cls in methods:
                            z=cls(o,a,k,m)
                            for x in h:z.update(x,True)
                            if z.query(k,m)!=d:raise AssertionError((cls,mask,k,m,h))
                            for x in a:
                                if x not in h and len(h)>=k:continue
                                z.update(x,x not in h)
                                if z.query(k,m)!=full(o,a,h^{x},k,m):raise AssertionError
                                z.update(x,x in h)
                                if z.query(k,m)!=d:raise AssertionError
                                count['method_changes']+=1
    print(dict(count),'mismatches 0')
if __name__=='__main__':audit()
