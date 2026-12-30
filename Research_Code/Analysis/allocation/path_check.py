"""Independent reference search by rank traversal and breadth-first search."""
from collections import deque,Counter
from itertools import combinations,product
from math import inf
from stability import distances
from matched_swaps import dist

def paths(h,sign,op,same):
    """Shortest legal routes, including disconnected witnesses."""
    queue=deque([(h,0)])
    visited={h};first=inf;strict=None if not sign[h] else inf
    while queue:
        x,d=queue.popleft()
        if sign[x]!=sign[h]:first=min(first,d)
        if sign[h] and sign[x]==-sign[h]:strict=min(strict,d)
        masks=[a|b for a in op if x&a for b in op if not x&b] if same else op
        for mask in masks:
            y=x^mask
            if y in sign and y not in visited:
                visited.add(y);queue.append((y,d+1))
    return first,strict

def verify():
    count=Counter()
    for n in range(1,7):
        for word in product('OCN',repeat=n):
            order=list(range(n))
            orig={i for i,v in enumerate(word) if v!='N'}
            new=[i for i,v in enumerate(word) if v=='N']
            core=sum(1<<i for i,v in enumerate(word) if v=='C')
            ops=[1<<i for i,v in enumerate(word) if v=='O']
            regs=[h for h in range(1<<n) if h&core==core and not any(h>>i&1 for i in new)]
            for k in range(1,n+1):
                for m in range(max(0,k-len(orig)),min(k,len(new))+1):
                    signs={}
                    for h in regs:
                        left=k-h.bit_count()
                        if left<m:continue
                        e=0
                        for i in order:
                            if left==0:break
                            if not h>>i&1:
                                left-=1;e+=int(word[i]=='N')
                        signs[h]=(m>e)-(m<e)
                    for h,sign in signs.items():
                        f=h.bit_count()
                        if not core:
                            booked={i for i in orig if h>>i&1}
                            c=[r+1+sum(x>r for x in booked) for r in new]
                            result=1 if m and k<c[m-1] else -1 if m<len(c) and k>=c[m] else 0
                            if sign!=result:raise ValueError('direction')
                            count['directions']+=1
                            if paths(h,signs,ops,False)!=distances(order,orig,booked,k,m):raise ValueError('toggle')
                            count['edits']+=1
                        if 0<m<len(new):
                            pool=[i for i,w in enumerate(word) if w=='O']
                            b=[[i for i in pool if i>j] for j in new[m-1:m+1]]
                            s=[len(v) for v in b]
                            u=[sum(1 for i in v if not (h>>i&1)) for v in b]
                            _,first,opp=dist(len(pool),len(orig)-f,*s,*u,m+len(orig)-k)
                            if (first,opp)!=paths(h,signs,ops,True):raise ValueError('swap')
                            count['exchange']+=1
            if not core:
                for m in range(1,len(new)):
                    profiles={}
                    for h in regs:
                        f=h.bit_count()
                        sig=[]
                        for k in range(f+m,len(orig)+m+1):
                            winners=[i for i in order if not (h>>i&1)][:k-f]
                            sig.append(m-sum(i in new for i in winners))
                        key=tuple((v>0)-(v<0) for v in sig)
                        thresholds=tuple(i+1+sum(h>>j&1 for j in range(i+1,n)) for i in new[m-1:m+1])
                        profiles.setdefault(f,[]).append((key,thresholds))
                    for profile in profiles.values():
                        for (a,b),(c,d) in combinations(profile,2):
                            if (a==c)!=(b==d):raise ValueError('equivalence')
                            count['pairs']+=1
    from pathlib import Path
    if Path('output').is_dir():
        with open('output/single_counts.json','w') as f:
            import json
            json.dump(dict(count),f)
    print(dict(count),'discrepancies 0')
if __name__=='__main__':verify()
