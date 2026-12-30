"""Target intervals for two specified registers."""
from pathlib import Path
from itertools import combinations
import csv
root=Path(__file__).resolve().parent
def read(f):
 with (root/f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def entrants(order,L,H,k):
 return len(set([i for i in order if i not in H][:k-len(H)])-L)
def test():
 n=0
 for size in range(1,8):
  order=list(range(size))
  for m in range(size+1):
   for orig in combinations(order,m):
    L=set(orig)
    for h in range(m+1):
     for core in combinations(L,h):
      H=set(core)
      for a in range(m-h+1):
       for pool in combinations(L-H,a):
        for d in range(a+1):
         for k in range(max(1,h+d),size+1):
          vals=[(set(s),entrants(order,L,H|set(s),k)) for s in combinations(pool,d)]
          seen={e for _,e in vals}
          assert seen==set(range(min(seen),max(seen)+1))
          for (s,e),(t,f) in combinations(vals,2):
           assert abs(e-f)<=len(s-t)
          n+=1
 # Restricted bundles invalidate unrestricted candidate extrema.
 def get(names):return {entrants('ABCXYZDEF',set('ABCDEF'),set(b),6) for b in names}
 assert get(['AE','BF'])=={2} and get(combinations('ABEF',2))=={1,2,3}
 assert get(['AB','EF'])=={1,3}
 return n
def export():
 sp=next(r for r in read('continuation.csv') if (r['pop'],r['spec'],r['cv'])==('all','T10','S'))
 rows=[('UPV full T10/S',sp['k'],sp['later_F'],sp['reference'],sp['constructed'],sp['M'],0,int(sp['k'])-int(sp['later_F']))]
 for r in read('../temporal/observed/allocations.csv'):
  if r['booking_pct_of_k']=='75':
   rows.append((r['term'],r['k'],r['protected'],r['flexible_entrants'],float(r['upper_from_half']),r['M'],r['minimum'],r['maximum']))
 with (root/'register_intervals.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow('sample k held reference alternative target reference_shift alternative_shift first_strict last_strict strict_count'.split())
  for label,*nums in rows:
   k,h,a,b,m,lo,hi=map(int,nums)
   assert lo<=a<m<b<=hi or lo<=m<=a<b<=hi
   strict=[j for j in range(lo,hi+1) if (j-a)*(j-b)<0]
   assert strict==list(range(a+1,b))
   w.writerow([label,k,h,a,b,m,m-a,m-b,strict[0],strict[-1],len(strict)])
if __name__=='__main__':print(test(),'families verified');export()
