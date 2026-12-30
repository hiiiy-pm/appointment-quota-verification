"""Exploratory allocation comparisons at fixed scores."""
from pathlib import Path
import csv
from itertools import combinations,permutations
root=Path(__file__).resolve().parents[1]
def read(path):
    with (root/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def change(e,m,lo,hi,rule):
    assert 0<=lo<=e<=hi and m>=0
    if rule=='minimum':return None if m>hi else max(e,m)-e
    if rule=='maximum':return None if m<lo else min(e,m)-e
    assert rule=='exact'
    return m-e if lo<=m<=hi else None
policies=['exact','minimum','maximum']
rows=[]
def add(series,group,update,register,m,lo,hi,e,delta=None):
    row=dict(series=series,group=group,update=update,register=register,target=m,low=lo,high=hi,flexible=e)
    for rule in policies:
        s=change(e,m,lo,hi,rule)
        row[rule]=s
        row[rule+'_case_difference']=None if s is None else 0 if s==0 else delta
    if row['exact'] is not None:assert row['exact']==row['minimum']+row['maximum']
    rows.append(row)
for a in read('stress/policy_contrasts.csv'):
    if a['Scenario']!='Reference':continue
    group=a['Group'];k,n=(2027,1014) if group.startswith('Full') else (1838,919)
    add('UPV 5% model target',group+'/'+a['Design'],a['List'],'reference',int(a['Fixed entrants']),0,k-n,int(a['Flexible entrants']),int(a['Difference']))
    assert rows[-1]['exact']==int(a['Shift'])
for a in read('secondary/common.csv'):
    if a['site']!='UPV':continue
    for key in ['reference','constructed']:
        add('UPV 7% common target',a['cohort']+'/'+a['fold']+'/'+a['design'],a['update'],key,int(a['target_20']),0,int(a['open_places']),int(a[key]))
for a in read('temporal/observed/allocations.csv'):
    for key,field in [('reference','flexible_entrants'),('constructed','upper_from_half')]:
        if key=='constructed' and a['booking_pct_of_k']!='75':continue
        delta=int(float(a['fixed_events']))-int(a['flexible_events']) if key=='reference' and a['fixed_events']!='NA' else None
        add('UK replay',a['term']+'/'+a['booking_pct_of_k']+'%','clicks',key,int(a['M']),int(a['minimum']),int(a['maximum']),int(float(a[field])),delta)
        raw=a['shift' if key=='reference' else 'constructed_shift']
        assert rows[-1]['exact']==(None if raw=='NA' else int(float(raw)))
assert len(rows)==108
def summary(selected,rule):
    return [sum(r[rule] is not None and (r[rule]>0)-(r[rule]<0)==i for r in selected) for i in [-1,0,1]]+[sum(r[rule] is None for r in selected)]
groups=[rows[:32],[r for r in rows[:32] if not any(x in r['group'] for x in ['/G/V10','/G/V26'])],rows[32:96:2],rows[33:96:2]]
assert [len(g) for g in groups]==[32,24,32,32]
def test():
    n=0
    for order in permutations(range(5)):
        for size in [2,3]:
            orig=set(range(size));pool=set(order)
            for f in range(size+1):
                for h in combinations(orig,f):
                    H=set(h)
                    opts=[set(x) for x in combinations(order,3) if H<=set(x)]
                    e=len((H|set([x for x in order if x not in H][:3-f]))-orig)
                    for m in range(4):
                        for rule in policies:
                            def allowed(x):
                                z=len(x-orig)
                                return {'exact':z==m,'minimum':z>=m,'maximum':z<=m}[rule]
                            valid=[x for x in opts if allowed(x)]
                            best=max(valid,key=lambda x:tuple(i in x for i in order)) if valid else None
                            s=change(e,m,3-size,min(3-f,5-size),rule)
                            assert s==(None if best is None else len(best-orig)-e)
                            n+=1
    print(n,'enumerated policy checks')
if __name__=='__main__':
    test()
    for g in groups:print([summary(g,x) for x in policies])
    with (root/'secondary/policy_meaning.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
