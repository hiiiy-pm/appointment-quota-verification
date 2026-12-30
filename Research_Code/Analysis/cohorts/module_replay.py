"""Two-date OULAD allocation scenarios."""
import csv
import sys
from pathlib import Path
from math import inf
from temporal.run import K, load, snapshot, rank
from seat_model import seat_cost
from disjoint_pools import local, combine
from swap_paths import entry, plan, replay

D = Path(__file__).resolve().parent
def save(dest, rows):
    with dest.open('w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def ranking(reg, daily, season):
    old, new = '2013'+season, '2014'+season
    ex = set(reg.loc[reg.code_presentation==old,'id_student'])
    a = snapshot(reg,daily,old,20,None,set())
    mods = sorted(a.code_module.unique())
    b = snapshot(reg,daily,new,20,mods,ex)
    assert set(b.index).isdisjoint(ex)
    early, _ = rank(a,b,reg,20,mods)
    def carry(x):
        subset = reg.merge(x.reset_index()[K], on=K, validate='one_to_one')
        return snapshot(subset,daily,x.code_presentation.iloc[0],41,mods,set())
    c, d = carry(a), carry(b)
    later, _ = rank(c,d,reg,41,mods)
    assert set(later.index) <= set(early.index)
    return b, list(early.index), list(later.index)

def one_pool(season, b, first, order):
    k = (len(first)+9)//10
    live, active = set(order), set(b.index[b.recent>0])
    original = set(first[:k]) & live
    locked = set(first[:(k+1)//2]) & live
    held = set(first[:(3*k+3)//4]) & live
    pool = original - locked
    chosen = held | set([x for x in order if x not in held][:k-len(held)])
    current = len(chosen-original)
    priority = dict(term=season, k=k, A=len(original), core=len(locked), F=len(held),
                    E=current, active=len(pool & active), K0=len(set(order[:k])-original),
                    restored=len(held-set(order[:k])), displaced_old=len((set(order[:k])&original)-chosen))
    pos = {x:i for i,x in enumerate(order)}
    new = [x for x in order if x not in original]
    below = {}
    for j in range(k-len(original),k-len(held)+2):
        group = {x for x in pool if pos[x]>pos[new[j-1]]}
        below[j] = len(group),len(group&active)
    assert min(below)>0
    return [dict(**priority,M=m,S1=below[m][0],active1=below[m][1],
                 S2=below[m+1][0],active2=below[m+1][1]) for m in sorted(below)[:-1]]

def split_design(b, first, order):
    k=(len(first)+9)//10
    modules=b.code_module.to_dict()
    groups=sorted(set(modules.values()))
    size={g:sum(m==g for m in modules.values()) for g in groups}
    cap={g:k*size[g]//len(first) for g in groups}
    rest=k-sum(cap.values())
    for g in sorted(groups,key=lambda g:(-(k*size[g]%len(first)),g))[:rest]:
        cap[g]+=1
    assert sum(cap.values())==k
    return k,[(g,cap[g],[x for x in first if modules[x]==g],
                [x for x in order if modules[x]==g]) for g in groups]

def module_analysis(season, b, first, order):
    k, design=split_design(b,first,order)
    m=(k+2)//5
    pools=[]; summary=[]; profiles=[]; codes={}
    for g,c,initial,live in design:
        assert 0<c<=len(live)
        orig=set(initial[:c])
        core=set(initial[:(c+1)//2])
        hold=set(initial[:(3*c+3)//4])
        labels=''.join('C' if x in core else 'H' if x in hold else 'O' if x in orig else 'N' for x in live)
        codes.update(zip(live,labels))
        pools.append((labels,c))
        costs=local(pools[-1])
        reachable=[q for q,w in costs.items() if w!=inf]
        summary.append(dict(term=season,module=g,day20=len(initial),day41=len(live),capacity=c,
                     originals=len(orig&set(live)),core=labels.count('C'),movable=labels.count('H'),
                     current=entry(labels,c),lo=min(costs),hi=max(costs),rmin=min(reachable),rmax=max(reachable)))
        for q,w in costs.items():
            profiles.append(dict(term=season,module=g,target=q,cost=w))
    assert set(codes)==set(order)
    pooled=[(''.join(codes[x] for x in order),k)]
    targets=[]; movements=[]
    for layout,system in [('separate',pools),('pooled',pooled)]:
        rows=[local(p) for p in system]
        full=combine(rows)
        current=sum(entry(*p) for p in system)
        possible=[j for j,w in full.items() if w!=inf]
        for q in sorted({min(full),m-1,m,m+1,max(full)}):
            status,path=plan(system,q,rows)
            length=inf if path is None else len(path)
            ip=seat_cost(system,q)
            print(season,layout,'target',q,'steps',length,'integer program',ip,flush=True)
            assert full.get(q,inf)==length==ip
            targets.append(dict(term=season,layout=layout,k=k,M=m,E=current,FeasibleMin=min(full),
                           FeasibleMax=max(full),ReachMin=min(possible),ReachMax=max(possible),
                           target=q,status=status,cost=length,integer_cost=ip))
            if path is not None:
                counts=replay(system,path)
                assert counts[0]==current and counts[-1]==q and len(counts)==length+1
                for step,(group,_,_) in enumerate([(0,None,None)]+path):
                    module=(design[group-1][0] if layout=='separate' else 'pooled') if group else 'start'
                    movements.append(dict(term=season,layout=layout,target=q,step=step,module=module,entry=counts[step]))
    return summary,profiles,targets,movements

def main(data,dest):
    dest.mkdir(exist_ok=True,parents=True)
    reg,daily=load(data)
    results=[[] for _ in range(5)]
    for term in 'BJ':
        args=ranking(reg,daily,term)
        results[0].extend(one_pool(term,*args))
        for lst,extra in zip(results[1:],module_analysis(term,*args)):
            lst.extend(extra)
    for name,rows in zip(('boundaries','modules','local_costs','module_targets','paths'),results):
        save(dest/(name+'.csv'),rows)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else D/'OULAD',
         Path(sys.argv[2]) if len(sys.argv)>2 else D/'output/ranks')

