"""Exact scenario enumeration by integer coefficients."""
from run import load,snapshot,rank,allocate,run,check,K
from bounds import bounds
from pathlib import Path
import csv,io,sys,json,zipfile,platform
import pandas as pd,numpy as np,sklearn,scipy
from math import comb
D=Path(__file__).resolve().parent
def freeze(b,s):
 # Day-20 bookings exclude later information and outcomes.
 k=(len(b)+9)//10;L=list(s.index[:k]);h=(k+1)//2;t=(3*k+3)//4
 P=L[h:];active=set(b.index[b.recent>0])
 # Conditional subset mass proportional to product of booked weights.
 w={'uniform':{i:1 for i in P},'active_x2':{i:1+int(i in active) for i in P},
    'inactive_x2':{i:1+int(i not in active) for i in P}}
 return L,h,t,w
def coeff(weights):
 # coefficients of product(1+w_i z), exact Python integers
 a=weights.count(1);b=weights.count(2)
 assert a+b==len(weights)
 c=[0]*(len(weights)+1)
 for i in range(a+1):
  v=comb(a,i)
  for j in range(b+1):c[i+j]+=v*(comb(b,j)<<j)
 return c
def count(pool,w,u,below,threshold):
 # With a fixed subset size, complementary unbooked weights 2/w give the same law.
 a=coeff([2//w[i] for i in pool if i in below])
 b=coeff([2//w[i] for i in pool if i not in below])
 mass=[a[j]*b[u-j] for j in range(max(0,u-len(b)+1),min(u,len(a)-1)+1)]
 low=max(0,u-len(b)+1)
 return sum(mass[max(0,threshold-low):]),sum(mass)
def evaluate(term,plan,order):
 L,h,t,weights=plan;k=len(L);M=(k+2)//5
 live=set(order);orig=set(L)&live;X=k-len(orig)
 core=set(L[:h])&live;ref=set(L[:t])&live
 check(X<=M<=k-t and len(live-orig)>M,'Target not universally feasible')
 def entry(H):return len(allocate(orig,order,H,k,M)[0]-orig)
 e=entry(ref);o=[i for i in order if i not in orig];pos={i:j for j,i in enumerate(order)}
 out=[]
 for scope,pool,u in [('all',L[h:],k-t),('matched',[i for i in L[h:] if i in live],len(orig)-len(ref))]:
  for name,w in weights.items():
   vals=[]
   for j in (M,M+1):
    below={i for i in orig-core if pos[i]>pos[o[j-1]]}
    vals.append(count(pool,w,u,below,j-X))
   (a,z),(b,z2)=vals
   check(z==z2 and z>=a>=b>=0 and z>0,'Nested events')
   if name=='uniform':check(z==comb(len(pool),u)*(2**u),'Uniform mass')
   out.append(dict(term=term,scope=scope,rule=name,k=k,target=M,initial=t,
    reference_held=len(ref),reference_entry=e,reference_shift=M-e,
    p_expand=(z-a)/z,p_tie=(a-b)/z,p_restrict=b/z,
    p_opposite=(b if M>e else z-a if M<e else 0)/z,
    opposite_possible=int((b if M>e else z-a if M<e else 0)>0)))
 return out
def replay(reg,daily,term):
 old,new='2013'+term,'2014'+term
 ex=set(reg.loc[reg.code_presentation==old,'id_student'])
 a=snapshot(reg,daily,old,20,None,set());mods=sorted(a.code_module.unique())
 b=snapshot(reg,daily,new,20,mods,ex)
 s,_=rank(a,b,reg,20,mods)
 plan=freeze(b,s)
 def carry(x):
  sub=reg.merge(x.reset_index()[K],on=K,validate='one_to_one')
  return snapshot(sub,daily,x.code_presentation.iloc[0],41,mods,set())
 t,_=rank(carry(a),carry(b),reg,41,mods)
 return evaluate(term,plan,list(t.index))
def main(path):
 reg,act=load(path)
 rows=[];p=[];r=[]
 for term in 'BJ':
  rows+=replay(reg,act,term)
  pp,rr=run(reg,act,term);p+=pp;r+=rr
 for name,values in [('performance',p),('allocations',r)]:
  ref=pd.read_csv(D/'observed'/(name+'.csv'))
  pd.testing.assert_frame_equal(ref,pd.DataFrame(values),check_dtype=False,atol=1e-9,rtol=0)
 for x in bounds():
  a,=[y for y in rows if y['term']==x['term'] and y['scope']==x['scope'] and y['rule']=='uniform']
  q=a['p_restrict']+(a['p_tie'] if x['j']==a['target'] else 0)
  check(x['p_ge_lower']-1e-12<=q<=x['p_ge_upper']+1e-12,'Bound failure')
 check(len(rows)==12,'Row count')
 for row in rows:
  ref,=[z for z in r if z['term']==row['term'] and z['booking_pct_of_k']==75]
  check((row['reference_entry'],row['reference_held'])==(ref['flexible_entrants'],ref['protected']),'Reference mismatch')
 status=dict(complete=True,design='booking_lottery',replay_match=True,rows=len(rows),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__)
 with zipfile.ZipFile(D/'Lottery.zip','x',compression=8) as z:
  z.writestr('exact.csv',pd.DataFrame(rows).to_csv(index=False))
  z.writestr('status.json',json.dumps(status,indent=2))
 print('Lottery.zip complete. 12 aggregate rows.')
if __name__=='__main__':main(Path(sys.argv[1] if len(sys.argv)>1 else 'data'))
