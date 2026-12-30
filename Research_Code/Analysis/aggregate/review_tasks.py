"""Review workload under unrestricted ranking."""
import csv
from inputs import OUTPUT, RESULTS, table_path
from pathlib import Path

def read(f):
    with table_path(RESULTS / f).open(encoding='utf-8-sig') as h:
        return list(csv.DictReader(h))
def key(x):return x['pop'], x['spec'], x['cv']
policy={key(x):x for x in read('turnover/policies.csv') if x['seed']=='0' and x['rule']=='as_ranked'}
pairs={key(x):x for x in read('direct/overlap.csv') if x['comparison']=='combined_vs_wifi'}
tasks=[]
for row in read('cells.csv'):
    k=key(row); v=policy[k]; w=pairs[k]
    n=20264 if k[0]=='all' else 18371
    size,a,b,u=(int(v[c]) for c in ('seats','LW_changed','W_changed','jointly_omitted_students'))
    r=int(w['changed'])
    assert size==int(w['k'])==int(w['common'])+r
    low=max(0,a+b-size,a-r,b-r); high=min(a,b,a+b-r,n-size-r)
    assert low<=u<=high
    old=a+b-u
    outside=2*r+u-old
    assert 0<=outside<=2*r and old>=u
    tasks.append(['Full' if k[0]=='all' else 'Retained',k[1]+'/'+k[2],a+b-high,a+b-low,old,u,f'{100*u/old:.1f}',outside,2*r+low,2*r+high,2*r+u])
assert len(tasks)==len(policy)==len(pairs)==16
with (OUTPUT/'rows/reviewtasks.tex').open('w') as f:
    for t in tasks:
        print(' & '.join(map(str,t))+r'\\',file=f)
with (OUTPUT/'review_capacity.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['task','budget','insufficient','sufficient','unresolved','fit_after_linkage'])
    for label,i in [('original',2),('combined',8)]:
        for b in (600,800):
            short=sum(b<t[i] for t in tasks)
            fits=sum(b>=t[i+1] for t in tasks)
            actual=sum(b>=t[i+2] for t in tasks)
            assert fits<=actual<=len(tasks)-short
            w.writerow([label,b,short,fits,len(tasks)-fits-short,actual])
