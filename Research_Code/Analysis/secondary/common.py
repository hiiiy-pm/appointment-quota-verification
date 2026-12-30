"""Post hoc comparison. Count each ranking once per target, never as an independent sample."""
from pathlib import Path
import csv
from collections import Counter
base=Path(__file__).resolve().parents[1]
def read(f):
    with open(base/f,encoding='utf-8-sig') as h:return list(csv.DictReader(h))
rows=[]
def record(site,cohort,spec,fold,model,k,prior,F,start,actual):
    cap=k-F
    upper=min(start,cap)
    assert 0<=actual<=upper and start-actual<=F-prior
    lower=max(0,start-(F-prior))
    low=actual+1 if upper>actual+1 else None
    high=upper-1 if low else None
    d=dict(site=site,cohort=cohort,design=spec,fold=fold,update=model,k=k,initial_bookings=prior,
        final_bookings=F,initial_entry=start,lower_bound=lower,reference=actual,constructed=upper,open_places=cap,
        first_opposite=low,last_opposite=high,number_opposite=max(0,upper-actual-1))
    for pct in range(5,36,5):
        m=(k*pct+50)//100
        d['target_'+str(pct)]=m
        d["guarantee_"+str(pct)]=("infeasible" if m>cap else "strict_restriction" if m<lower else "strict_expansion" if m>upper else "opposite_demonstrated" if actual<m<upper else "unresolved")
        d['result_'+str(pct)]=('infeasible' if m>cap else 'opposite' if actual<m<upper else
            'tie_in_at_least_one' if m in (actual,upper) else 'both_restrict' if m<actual else 'both_expand')
    rows.append(d)
groups={}
for r in read('validation/observed/grid.csv'):
    if r['omit_coverage']=='False' and int(r['q'])==10:
        groups.setdefault((r['pop'],r['spec'],r['cv']),{})[int(r['f'])]=r
for key,g in sorted(groups.items()):
    for model in ['LW','W']:
        c='free_'+model+'_changes'
        a,b=g[5],g[7]
        record('UPV',*key,model,int(a['k']),int(a['offers']),int(b['offers']),int(a[c]),int(b[c]))
ext={r['term']:r for r in read('extension/observed/external.csv')}
for r in read('replay/OULAD.csv'):
    if r['rule']!='ranked':continue
    t=r['term'];a=ext[t]
    assert a['n']==r['n'] and a['k']==r['seats'] and int(a['ranked_a'])==int(r['original_M'])
    for model,tag,field in [('addition','a','add_changes'),('substitution','b','sub_changes')]:
        record('OULAD',t,'day41','year',model,int(a['k']),0,int(r['offers']),int(a['ranked_'+tag]),int(float(r[field])))
assert len(rows)==36
with open(base/'secondary/common.csv','w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for model in ['LW','W','addition','substitution']:
    sub=[r for r in rows if r['update']==model]
    print(model,Counter(r['result_20'] for r in sub),[(r['cohort'],r['design'],r['fold']) for r in sub if r['result_20']=='opposite'])
    print('Opposing directions by target', [sum(r['result_'+str(p)]=='opposite' for r in sub) for p in range(5,36,5)])
    if len(sub)==2:print([(r['first_opposite'],r['last_opposite']) for r in sub])
