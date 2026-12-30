"""Constructive allocation comparisons from the observed grid."""
import csv
from pathlib import Path
base=Path(__file__).resolve().parent
groups={}
for r in csv.DictReader(open(base.parent/'validation/observed/grid.csv',encoding='utf-8-sig')):
    if r['omit_coverage']=='False' and int(r['q'])==10:
        groups.setdefault((r['pop'],r['spec'],r['cv']),{})[int(r['f'])]=r
rows=[]
for key,g in sorted(groups.items()):
    a=g[5]
    k,m,f,e=[int(a[z]) for z in ['k','M','offers','free_W_changes']]
    assert e>m and len(g)==11
    for level in range(6,11):
        b=g[level];h=int(b['offers']);u=int(b['free_W_changes'])
        assert k==int(b['k']) and m==int(b['M']) and h>=f
        best=min(e,k-h)
        assert u<=best
        if u<m and k-h>=m:
            rows.append(dict(pop=key[0],spec=key[1],cv=key[2],k=k,M=m,F5=f,e5=e,
                later_pct=level,later_F=h,reference=u,constructed=best,
                reference_shift=m-u,constructed_shift=m-best,entry_gap=best-u))
            break
assert len(groups)==16 and len(rows)==12 and all(r['constructed_shift']<0 for r in rows)
with open(base/'continuation.csv','w',newline='') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),min(r['entry_gap'] for r in rows),max(r['entry_gap'] for r in rows))
