"""Information in aggregate counts and named allocations."""
from pathlib import Path
from csv import DictReader,DictWriter
from itertools import combinations
from collections import defaultdict
root=Path(__file__).resolve().parent
def read(path):
 with (root/path).open(encoding='utf-8-sig') as f:return list(DictReader(f))
def save(name,data):
 with (root/name).open('w',newline='') as f:
  w=DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def make():
 pairs=[]
 def add(label,k,h,m,a,b):
  k,h,m,a,b=map(int,(k,h,m,a,b))
  assert 0<=a<=b<=k-h and m<=k-h
  lower=(b-a+1)//2
  assert lower==min(max(abs(i-a),abs(i-b)) for i in range(a,b+1))
  pairs.append(dict(design=label,k=k,held=h,target=m,reference=a,alternative=b,change_A=m-a,change_B=m-b,opposite=int(a<m<b),worst_error_floor=lower))
 for r in read('common.csv'):
  if r['site']=='UPV':
   add('/'.join(r[j] for j in ['cohort','design','fold','update']),r['k'],r['final_bookings'],r['target_20'],r['reference'],r['constructed'])
 for r in read('../temporal/observed/allocations.csv'):
  if r['booking_pct_of_k']=='75':
   add(r['term'],r['k'],r['protected'],r['M'],r['flexible_entrants'],float(r['upper_from_half']))
 assert len(pairs)==34
 sp=pairs[:32]
 assert sum(r['opposite'] for r in sp)==4
 assert all(r['opposite']==int('/T10/' in r['design'] and r['design'].endswith('/W')) for r in sp)
 assert (min(r['worst_error_floor'] for r in sp),max(r['worst_error_floor'] for r in sp))==(2,48)
 assert [(r['opposite'],r['worst_error_floor']) for r in pairs[-2:]]==[(1,16),(0,28)]
 save('information_pairs.csv',pairs)
 examples=example_allocations()
 save('six_places.csv',examples)
 return pairs,examples

def example_allocations():
 """Enumerate how the two protected bookings affect the six-seat example."""
 order='ABCXYZDEF';outs=set('XYZ');examples=[]
 for hh in combinations('ABCDEF',2):
  H=set(hh);q=[i for i in order if i not in H]
  free=H|set(q[:4]);e=len(free&outs)
  for m in range(4):
   fixed=H|set([i for i in q if i in outs][:m])|set([i for i in q if i not in outs][:4-m])
   assert len(fixed)==6 and len(free-fixed)==abs(m-e)
   examples.append(dict(held=''.join(hh),target=m,by_score=e,shift=m-e,gain=''.join(sorted(fixed-free)),lost=''.join(sorted(free-fixed))))
 assert {(r['held'],r['by_score'],r['gain'],r['lost']) for r in examples if r['held'] in ['AE','CE'] and r['target']==3}=={('AE',2,'Z','C'),('CE',2,'Z','B')}
 return examples
if __name__=='__main__':
 p,s=make();print(len(p),'register pairs and',len(s),'synthetic allocations verified')
