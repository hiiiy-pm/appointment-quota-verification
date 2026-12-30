"""Target-specific recurrence checked by explicit single-swap paths."""
from collections import deque,Counter
from itertools import product
from math import inf
from disjoint_pools import cases,local

def one_target(rows,target,current=None):
    # Each row maps attainable counts to distances. Only the current count has distance zero.
    if current is None:current=[next(q for q,d in row.items() if d==0) for row in rows]
    change=target-sum(current)
    if not change:return 0
    step=1 if change>0 else -1
    gap=abs(change)
    state=[0]+[inf]*gap
    for row,e in zip(rows,current):
        nxt=state.copy()
        for j in range(1,gap+1):
            cost=row.get(e+step*j,inf)
            if cost==inf:break
            for z in range(j,gap+1):
                nxt[z]=min(nxt[z],state[z-j]+cost)
        state=nxt
    return state[gap]

def profile(pools):
    def entry(state):
        total=0
        for tags,(_,k) in zip(state,pools):
            left=k-tags.count('H')-tags.count('C')
            for label in tags:
                if not left:break
                if label in 'NO':
                    total+=int(label=='N')
                    left-=1
        return total
    start=tuple(row[0] for row in pools)
    Q=deque([(start,0)])
    seen={start};ans={}
    while Q:
        v,d=Q.popleft()
        ans.setdefault(entry(v),d)
        for i,p in enumerate(v):
            for j,x in enumerate(p):
                if x!='H':continue
                for k,y in enumerate(p):
                    if y!='O':continue
                    a=list(p);a[j],a[k]=a[k],a[j]
                    w=v[:i]+(''.join(a),)+v[i+1:]
                    if w not in seen:
                        seen.add(w);Q.append((w,d+1))
    return ans

def check():
    census=[]
    for n,c in [(3,2),(4,3)]:
        options=[x for x in cases(n) if c==2 or (set('HON')<=set(x[0]) and x[1]==2)]
        maps={x:local(x) for x in options};counts=Counter()
        for pools in product(options,repeat=c):
            rows=[maps[p] for p in pools]
            truth=profile(pools)
            start=[next(q for q,d in row.items() if d==0) for row in rows]
            for z in range(sum(map(min,rows)),sum(map(max,rows))+1):
                d=one_target(rows,z,start)
                if truth.get(z,inf)!=d:raise ValueError((pools,z,d,truth))
                counts['unreachable' if d==inf else 'current' if d==0 else 'positive']+=1
        census.append([c,counts['current'],counts['positive'],counts['unreachable'],sum(counts.values())])
        print(c,len(options)**c,dict(counts),sum(counts.values()),'mismatches 0')
    p=[('OOONOOONHHHHHH',8),('OOOONNHHHH',6)]
    rows=list(map(local,p))
    print('local costs',rows)
    import json
    from pathlib import Path
    if Path('output').is_dir():
        Path('output/multi_counts.json').write_text(json.dumps([census,p,rows]))
    t=profile(p)
    print('target 2',one_target(rows,2),'shortest path',t[2])
    if t[2]!=4 or one_target(rows,2)!=4:raise ValueError
if __name__=='__main__':check()
