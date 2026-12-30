"""Attendance sensitivity under hypothetical response rates."""
import csv,itertools as it
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):
 with (root.parent/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader()
  for row in rows:w.writerow({k:round(v,8) if type(v)==float else v for k,v in row.items()})
def bounds(k,F,A,U,e,c,delta,M):
 # Cancellers leave this round. The pool competing for unbooked places does not change.
 assert 0<=c<=F<=A and F<=k<=A+U
 v=k-F;w=v+delta+c
 if w<0 or w>A-F+U:return dict(status='capacity')
 lo=max(0,w-(A-F),e+min(0,w-v));hi=min(w,U,e+max(0,w-v))
 assert lo<=hi
 if not max(0,w-(A-F))<=M<=min(w,U):return dict(status='target',low=lo,high=hi)
 return dict(status='ok',low=lo,high=hi,shift_low=M-hi,shift_high=M-lo)
def capacity():
 out=[]
 for r in read('temporal/observed/allocations.csv'):
  if r['booking_pct_of_k']!='75':continue
  t=r['term'];N=next(int(z['test']) for z in read('temporal/observed/performance.csv') if z['term']==t and z['day']=='41')
  k,F,X,M=[int(r[q]) for q in ('k','protected','original_exits','M')]
  for field,c,d in it.product(['flexible_entrants','upper_from_half'],[0,1,2,3,5,10,20,30,60],[-35,-30,-10,-3,-2,0,2,3,10,35]):
   e=int(float(r[field]))
   out.append(dict(term=t,register='reference' if field=='flexible_entrants' else 'alternative',cancel=c,delta=d,k=k,F=F,A=k-X,U=N-k+X,M=M,e=e,**bounds(k,F,k-X,N-k+X,e,c,d,M)))
 return out
def response(K,F,P,H,N,G,p,q,s,rule):
 # F booked, H booked PT, P PT selected, N population, G PT population.
 a=P-H;b=K-F-a
 assert 0<=H<=P<=K and min(a,b)>=0 and G-P>=a and N-G-(K-P)>=b
 x=a*(1-p);y=b*(1-q)
 if rule=='none':u=v=0
 elif rule=='uniform':
  u=(x+y)*(G-P)/(N-K);v=x+y-u
 else:
  assert rule=='same_mode';u=x;v=y
 pt=H+a*p+u*p;ft=F-H+b*q+v*q
 assert 0<=pt+ft<=K+1e-8
 return dict(PT_confirm=pt,FT_confirm=ft,PT_expected=pt*(1-s),FT_expected=ft*(1-s),expected=(pt+ft)*(1-s),unused=K-pt-ft,no_shows=(pt+ft)*s,utilisation=(pt+ft)*(1-s)/K)
def uptake():
 out=[]
 idx={(r['population'],r['fields'],r['fold'],r['proposal']):int(r['booked_PT']) for r in read('study_mode/study_mode_bounds.csv')}
 for r in read('study_mode/flows.csv'):
  if (r['mode'],r['f'],r['step'])!=('PT','5','combined'):continue
  key=tuple(r[k] for k in ('pop','spec','fold','proposal'))
  N=20264 if key[0]=='all' else 18371;K=(N+9)//10;F=(N+19)//20
  P=int(r['after']);G=int(r['n']);H=idx[key]
  for p,q,s,rule in it.product([.4,.6,.8],[.6,.8,1.],[0,.1,.2],['none','uniform','same_mode']):
   out.append(dict(zip(('pop','spec','fold','proposal'),key),K=K,F=F,P=P,H=H,N=N,G=G,p_PT=p,p_FT=q,no_show_rate=s,rule=rule,**response(K,F,P,H,N,G,p,q,s,rule)))
 return out
if __name__=='__main__':
 a=capacity();b=uptake();assert len(a)==360 and len(b)==2592
 save('capacity.csv',a);save('uptake.csv',b);print(len(a),len(b))
