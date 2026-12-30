from scenarios import *
from math import isclose
from collections import defaultdict
def test():
 n=0
 for N in range(1,9):
  for v in range(N+1):
   for w in range(N+1):
    for U in range(N+1):
     groups=defaultdict(list)
     for a in it.combinations(range(N),U):
      groups[sum(j<v for j in a)].append(sum(j<w for j in a))
     for e,ys in groups.items():
      for c in (0,1,2):
       r=bounds(v+2,2,N-U+2,U,e,c,w-v-c,min(ys))
       assert r['status']=='ok' and (r['low'],r['high'])==(min(ys),max(ys))
       n+=1
 for r in capacity():
  if r['term']=='B' and -27<=r['cancel']+r['delta']<=2:
   assert r['status']=='ok'
   assert (r['shift_low']>0 if r['register']=='reference' else r['shift_high']<0)
 for r in uptake():
  assert isclose(r['unused']+r['no_shows']+r['expected'],r['K'])
  assert isclose(r['PT_expected']+r['FT_expected'],r['expected'])
  if r['p_PT']==r['p_FT']==1:assert isclose(r['utilisation'],1-r['no_show_rate'])
  if r['rule']=='same_mode':
   p=r['p_PT']; q=r['p_FT'];a=r['P']-r['H'];b=r['K']-r['F']-a
   assert isclose(r['unused'],a*(1-p)**2+b*(1-q)**2,abs_tol=1e-8)
  if r['rule']=='uniform' and r['p_PT']==r['p_FT']:
   assert isclose(r['unused'],(r['K']-r['F'])*(1-r['p_PT'])**2,abs_tol=1e-8)
 assert response(4,1,2,1,12,5,1,1,0,'none')['expected']==4
 print(n,'rank bounds checked')
if __name__=='__main__':test()
