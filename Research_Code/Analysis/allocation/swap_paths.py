"""Shortest exchange paths to a target total. Ranks and pool indices start at one."""
from math import inf
from itertools import product
from disjoint_pools import cases,local
from target_audit import profile

def entry(labels,k):
    nfree=k-labels.count('H')-labels.count('C')
    return ''.join(x for x in labels if x in 'ON')[:nfree].count('N')

def local_path(pool,q,d):
    tags,k=pool
    e=entry(tags,k)
    if q==e:return []
    up=q>e
    j=q if up else q+1
    rank=[i for i,x in enumerate(tags,1) if x=='N'][j-1]
    holders=[i for i,x in enumerate(tags,1) if x=='H' and (i>rank)==up]
    free=[i for i,x in enumerate(tags,1) if x=='O' and (i<rank)==up]
    if min(len(holders),len(free))<d:raise ValueError('Insufficient exchange partners')
    return list(zip(holders[:d],free[:d]))

def plan(pools,t,rows=None):
    if rows is None:rows=[local(p) for p in pools]
    if not sum(map(min,rows))<=t<=sum(map(max,rows)):
        return 'infeasible',None
    current=[entry(*p) for p in pools]
    cost,history=forward(rows,current,t)
    if cost==inf:return 'unreachable',None
    return 'reachable',traceback_path(pools,rows,current,t,cost,history)

def forward(rows,current,t):
    diff=t-sum(current);gap=abs(diff);step=1 if diff>=0 else -1
    costs=[0]+[inf]*gap
    history=[]
    for row,e in zip(rows,current):
        nxt=costs.copy();back=[0]*(gap+1)
        for j in range(1,gap+1):
            w=row.get(e+j*step,inf)
            if w==inf:break
            for z in range(j,gap+1):
                y=costs[z-j]+w
                if y<nxt[z]:nxt[z]=y;back[z]=j
        costs=nxt;history.append(back)
    return costs[gap],history

def traceback_path(pools,rows,current,t,cost,history):
    gap=abs(t-sum(current))
    step=1 if t>=sum(current) else -1
    z=gap;steps=[]
    for i in reversed(range(len(pools))):
        j=history[i][z];q=current[i]+step*j
        for a,b in local_path(pools[i],q,rows[i][q]):steps.append((i+1,a,b))
        z-=j
    if z or len(steps)!=cost:raise ValueError('Traceback error')
    return steps

def replay(pools,steps):
    lists=[list(t) for t,k in pools]
    def total():
        result=0
        for row,(_,k) in zip(lists,pools):
            reserved={i for i,x in enumerate(row) if x in 'CH'}
            vacant=k-len(reserved)
            if vacant<0:raise ValueError('Capacity')
            chosen=sorted(set(range(len(row)))-reserved)[:vacant]
            result+=sum(row[x]=='N' for x in chosen)
        return result
    counts=[total()]
    for i,a,b in steps:
        if not 1<=i<=len(lists):raise ValueError('Pool')
        row=lists[i-1]
        if min(a,b)<1 or max(a,b)>len(row) or row[a-1]!='H' or row[b-1]!='O':
            raise ValueError('Illegal swap')
        row[a-1],row[b-1]='O','H'
        counts.append(total())
    return counts

def verify():
    for n,c in [(3,2),(4,3)]:
        sets=[p for p in cases(n) if c==2 or (set('HON')<=set(p[0]) and p[1]==2)]
        cache={p:local(p) for p in sets}
        zero=changed=unreach=moves=0
        for pools in product(sets,repeat=c):
            rows=[cache[p] for p in pools]
            oracle=profile(pools)
            for t in range(sum(map(min,rows)),sum(map(max,rows))+1):
                status,path=plan(pools,t,rows)
                if t not in oracle:
                    if status!='unreachable':raise AssertionError
                    unreach+=1
                    continue
                if status!='reachable' or len(path)!=oracle[t]:raise AssertionError
                trace=replay(pools,path)
                if trace[-1]!=t:raise AssertionError
                if path:changed+=1;moves+=len(path)
                else:zero+=1
        print(c,'current',zero,'positive',changed,'unreachable',unreach,'moves',moves)
    pools=[('OOONOOONHHHHHH',8),('OOOONNHHHH',6)]
    status,path=plan(pools,2)
    print(status,path,replay(pools,path))
    if plan(pools,5)[0]!='infeasible':raise AssertionError
if __name__=='__main__':verify()
