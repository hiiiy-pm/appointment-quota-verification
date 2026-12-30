"""Swap costs for disjoint pools with one local capacity per ranking.
N = newcomer, C = locked booking, H = exchangeable booking, O = free original."""
from itertools import combinations,product
from math import inf
from matched_swaps import cross

def local(pool):
    labels,k=pool
    n=len(labels)
    if set(labels)-set('NCHO') or not 0<=k<=n: raise ValueError(pool)
    u=labels.count('O'); size=u+labels.count('H')
    f=labels.count('C')+labels.count('H')
    if f>k:raise ValueError('commitments exceed capacity')
    newcomers=labels.count('N'); A=n-newcomers
    low=max(0,k-A);high=min(k-f,newcomers)
    admit=[0];exclude=[inf];s=size;b=u;j=e=0
    for tag in labels:
        s-=tag in 'HO';b-=tag=='O'
        if tag=='N':
            j+=1;t=A+j-k
            admit.append(cross(size,u,s,b,t,True))
            exclude.append(cross(size,u,s,b,t,False))
            e+=b>=t
    exclude.append(0)
    costs={q:(admit[q] if q>e else exclude[q+1] if q<e else 0)
           for q in range(low,high+1)}
    return costs

def combine(tables):
    dp={0:0}
    for row in tables:
        new={}
        for q,d in row.items():
            for z,c in dp.items():
                new[z+q]=min(new.get(z+q,inf),d+c)
        dp=new
    return dp

def solve(pools,m):
    """Feasibility of exact target; swap distance to each sign relative to it."""
    dp=combine(map(local,pools))
    if m not in dp:return {'feasible':False}
    return {'feasible':True,'expand':min((d for q,d in dp.items() if q<m),default=inf),
            'tie':dp[m],'restrict':min((d for q,d in dp.items() if q>m),default=inf)}

def direct(pool):
    labels,k=pool
    ids=set(range(len(labels)))
    core={i for i in ids if labels[i]=='C'}
    h={i for i in ids if labels[i]=='H'}
    free={i for i in ids if labels[i] in 'HO'}
    feasible={sum(labels[x]=='N' for x in a) for a in combinations(ids,k) if core|h<=set(a)}
    outputs=[]
    for g in combinations(free,len(h)):
        booked=core|set(g)
        fill=sorted(ids-booked)[:k-len(booked)]
        outputs.append((sum(labels[x]=='N' for x in fill),len(h-set(g))))
    return feasible,outputs

def cases(limit):
    for n in range(1,limit+1):
        for tags in product('NCHO',repeat=n):
            for k in range(max(1,tags.count('C')+tags.count('H')),n+1):
                yield (''.join(tags),k)

def verify():
    for size,count in [(3,2),(4,3)]:
        data=[(local(p),direct(p)) for p in cases(size) if count==2 or (set('HON')<=set(p[0]) and p[1]==2)]
        tests=entries=unreachable=positive=0
        for bundle in product(data,repeat=count):
            dp=combine([r[0] for r in bundle])
            totals={sum(a) for a in product(*(r[1][0] for r in bundle))}
            truth={q:inf for q in totals}
            for dest in product(*(r[1][1] for r in bundle)):
                z=sum(x[0] for x in dest)
                truth[z]=min(truth[z],sum(x[1] for x in dest))
            if dp!=truth:raise AssertionError((bundle,dp,truth))
            tests+=1;entries+=len(dp)
            unreachable+=sum(v==inf for v in dp.values())
            positive+=sum(0<v<inf for v in dp.values())
        print(count,'pools, size <=',size,'systems',tests,'totals',entries,'unreachable',unreachable,'positive finite',positive,'mismatches 0')
    pair=[('CNNOO',3),('CNNOO',3)]
    merged=[('CNNOOCNNOO',6)]
    print('separate',solve(pair,3),'merged',solve(merged,3))
    assert solve(pair,3)['restrict']==solve(merged,3)['expand']==0
    pair=[('ONH',2),('ONH',2)]
    print('two-swap example',solve(pair,1))
    assert solve(pair,1)['restrict']==2
if __name__=='__main__':verify()
