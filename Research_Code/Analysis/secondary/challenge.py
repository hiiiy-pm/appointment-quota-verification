"""Exploratory adversarial allocation checks."""
from pathlib import Path
import csv
from collections import Counter
D=Path(__file__).resolve().parent
def read(f):
 with (D/f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def key(r):return (r['pop'],r['spec'],r['cv'],r.get('omit_coverage','False'))
grid={(key(r),int(r['f'])):r for r in read('../validation/observed/grid.csv') if int(r['q'])==10}
out=[]
for (g,f),r in sorted(grid.items()):
 if f<5:continue
 k=int(r['k']);v=k-int(r['offers'])
 for u in ('LW','W'):
  col='free_'+u+'_changes'
  a=int(r[col]);b=min(int(grid[g,5][col]),v)
  assert 0<=a<=b
  for s in range(5,36,5):
   m=(s*k+50)//100
   result='infeasible' if m>v else 'opposite' if a<m<b else 'expand' if b<m else 'restrict' if a>m else 'tie_at_least_one'
   out.append(dict(zip(('pop','spec','cv','omit'),g),update=u,f=f,share=s,k=k,vacancies=v,target=m,reference=a,maximum=b,result=result,first_increase_needed=m-a+1 if result=='opposite' else '',quarter=int(a<m<a+(b-a)//4),half=int(a<m<a+(b-a)//2)))
assert len(out)==2016
with (D/'challenge.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
rows=read('continuation.csv')
assert len(rows)==12
for r in rows:
 m=int(r['M']);v=int(r['k'])-int(r['later_F'])
 assert int(r['reference'])<m<min(int(r['e5']),v)==int(r['constructed'])
for omit in ['False','True']:
 for f in range(5,11):
  z=[r for r in out if r['omit']==omit and r['f']==f]
  p=[r for r in z if r['share']==20]
  print(omit,f,Counter(r['result'] for r in p),[sum(r['result']=='opposite' for r in z if r['share']==s) for s in range(5,36,5)])
  if f==7:
   for r in p:
    if r['result']=='opposite':print(*r.values())
for r in read('../temporal/observed/allocations.csv'):
 if r['booking_pct_of_k']=='75':
  a,m,b=map(lambda c:int(float(r[c])),('flexible_entrants','M','upper_from_half'))
  print(r['term'],a,m,b,a+(b-a)//4,a+(b-a)//2)
base=[r for r in out if r['omit']=='False' and r['f']==7]
for c in read('common.csv'):
 if c['site']!='UPV':continue
 for s in range(5,36,5):
  r,=[r for r in base if (r['pop'],r['spec'],r['cv'],r['update'],r['share'])==(c['cohort'],c['design'],c['fold'],c['update'],s)]
  assert (r['reference'],r['maximum'],r['target'])==tuple(int(c[t]) for t in ['reference','constructed','target_'+str(s)])
  assert r['result']==c['result_'+str(s)] or 'both_'+r['result']==c['result_'+str(s)] or (r['result']=='tie_at_least_one' and 'tie' in c['result_'+str(s)])
