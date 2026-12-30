"""Allocation bounds conditional on observed counts."""
from math import comb
import csv
from pathlib import Path
D=Path(__file__).parent
def tail(n,s,u,t):
 return sum(comb(s,j)*comb(n-s,u-j) for j in range(t,min(u,s)+1) if u-j<=n-s)/comb(n,u)
def bounds():
 with (D/'observed/allocations.csv').open() as h: rows={(r['term'],int(r['booking_pct_of_k'])):r for r in csv.DictReader(h)}
 for term in 'BJ':
  a,r=rows[term,50],rows[term,75]
  k,m,x,h,e=map(int,[r['k'],r['M'],r['original_exits'],a['initial'],a['flexible_entrants']])
  b=int(r['initial']);f=int(r['flexible_entrants']);v=int(r['protected'])
  n=k-x-int(a['protected']);u=k-x-v
  # Below outsider j: e>=j implies at least e-X below; e<j implies at most e-X below.
  for j in (m,m+1):
   assert e>=j
   lo=max(e-x,f-x if f>=j else 0)
   hi=n if f>=j else min(n,f-x+n-u)
   for label,N,U in [('all',k-h,k-b),('matched',n,u)]:
    yield dict(term=term,scope=label,j=j,N=N,U=U,threshold=j-x,lo=lo,hi=hi,p_ge_lower=tail(N,lo,U,j-x),p_ge_upper=tail(N,hi,U,j-x))
if __name__=='__main__':
 data=list(bounds())
 with (D/'bounds.csv').open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
