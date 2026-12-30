"""Strict reversal distances under matched uniform completion."""
from math import comb,inf
from collections import Counter
from itertools import product,combinations
from pathlib import Path
import csv
from boundary_check import full
D=Path(__file__).resolve().parent
def cross(n,u,s,b,t,admit):
    lo=max(0,u+s-n);hi=min(u,s)
    if not lo<=b<=hi:raise ValueError
    if admit:return max(0,t-b) if hi>=t else inf
    return max(0,b-t+1) if lo<t else inf
def dist(n,u,s1,s2,b1,b2,t):
    if b1<t:return 'expand',cross(n,u,s1,b1,t,True),cross(n,u,s2,b2,t+1,True)
    if b2>=t+1:return 'restrict',cross(n,u,s2,b2,t+1,False),cross(n,u,s1,b1,t,False)
    return 'tie',min(cross(n,u,s1,b1,t,False),cross(n,u,s2,b2,t+1,True)),None
def verify():
    checks=strict=0
    for size in range(2,8):
        o=list(range(size))
        for tags in product('NAC',repeat=size):
            newcomers=[i for i in o if tags[i]=='N']
            core={i for i in o if tags[i]=='C'}
            pool={i for i in o if tags[i]=='A'}
            a=core|pool;n=len(pool)
            for m in range(1,len(newcomers)):
                low1,low2=[{x for x in pool if x>newcomers[j-1]} for j in (m,m+1)]
                for u in range(n+1):
                    states=[set(g) for g in combinations(sorted(pool),u)]
                    for k in range(len(a)-u+m,len(a)+m+1):
                        signs=[full(o,a,a-g,k,m) for g in states]
                        for g,sign in zip(states,signs):
                            d,first,opp=dist(n,u,len(low1),len(low2),len(low1&g),len(low2&g),m+len(a)-k)
                            if d!=sign or first!=min((len(g-h) for h,e in zip(states,signs) if e!=sign),default=inf):raise AssertionError
                            checks+=1
                            if sign!='tie':
                                strict+=1
                                if opp!=min((len(g-h) for h,e in zip(states,signs) if e not in ('tie',sign)),default=inf):raise AssertionError
    print('states',checks,'strict',strict,'mismatches 0')
def pmf(n,u,s1,s2,t):
    den=comb(n,u)
    out=Counter()
    for a in range(min(u,s2)+1):
        for b in range(min(u-a,s1-s2)+1):
            if u-a-b>n-s1:continue
            mass=comb(s2,a)*comb(s1-s2,b)*comb(n-s1,u-a-b)
            out[dist(n,u,s1,s2,a+b,a,t)]+=mass
    if sum(out.values())!=den:raise AssertionError
    return out
def infer(n,u,t,p):
    def tail(s):
        return sum(comb(s,x)*comb(n-s,u-x) for x in range(max(0,t,u+s-n),min(u,s)+1))/comb(n,u)
    unique,=[s for s in range(n+1) if abs(tail(s)-p)<1e-12]
    return unique
def quantile(counts,q):
    for x in sorted(counts):
        if sum(v for k,v in counts.items() if k<=x)>=q*sum(counts.values()):return x
def analyse():
    rows=list(csv.DictReader((D/'lottery/returned/exact.csv').open()))
    alloc=list(csv.DictReader((D/'lottery/observed/allocations.csv').open()))
    (D/'output').mkdir(exist_ok=True)
    with (D/'output/inverted.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['term','sign','first_swaps','opposite_swaps','mass','denominator','probability'])
        for term in 'BJ':
            a,r=[x for x in alloc if x['term']==term and int(x['booking_pct_of_k']) in (50,75)]
            eligible=int(r['k'])-int(r['original_exits'])
            n=eligible-int(a['protected']);u=eligible-int(r['protected'])
            t=int(r['M'])-int(r['original_exits'])
            pairs=[]
            for scope in ['all','matched']:
                row,=[x for x in rows if (x['term'],x['scope'],x['rule'])==(term,scope,'uniform')]
                N,U=(n,u) if scope=='matched' else (int(r['k'])-int(a['initial']),int(r['k'])-int(r['initial']))
                pairs.append((infer(N,U,t,1-float(row['p_expand'])),infer(N,U,t+1,float(row['p_restrict']))))
            if pairs[0]!=pairs[1]:raise AssertionError
            s1,s2=pairs[1];out=pmf(n,u,s1,s2,t);den=sum(out.values())
            print(term,n,u,s1,s2,t)
            for (sign,f,d),weight in sorted(out.items()):w.writerow([term,sign,f,d,weight,den,weight/den])
            for sign in ('expand','tie','restrict','strict'):
                c=Counter();first=Counter()
                for (ss,f,d),v in out.items():
                    if ss==sign or (sign=='strict' and ss!='tie'):
                        c[d]+=v;first[f]+=v
                total=sum(c.values())
                if sign!='strict' and abs(total/den-float(row['p_'+sign]))>1e-12:raise AssertionError
                if sign=='tie':continue
                print(sign,'first median',quantile(first,.5),'opposite quartiles',[quantile(c,q) for q in (.25,.5,.75)],'within 2,5,10',[sum(v for k,v in c.items() if k<=z)/total for z in (2,5,10)])
if __name__=='__main__':verify();analyse()
