"""Aggregate checks and an exploratory benchmark using two independent draws."""
from pathlib import Path
import csv,json,math
from bounds import bounds,tail
D=Path(__file__).resolve().parent
def read(f):
 with (D/f).open() as h:return list(csv.DictReader(h))
def close(a,b):return abs(a-b)<1e-12
s=json.loads((D/'returned/status.json').read_text())
assert s['complete'] and s['replay_match'] and s['rows']==12
data=read('returned/exact.csv')
ref={x['term']:x for x in read('observed/allocations.csv') if x['booking_pct_of_k']=='75'}
keys={(x['term'],x['scope'],x['rule']) for x in data}
assert len(data)==12 and keys=={(t,h,w) for t in 'BJ' for h in ('all','matched') for w in ('uniform','active_x2','inactive_x2')}
for x in data:
 r=ref[x['term']]
 for a,b in zip(('k','target','initial','reference_held','reference_entry','reference_shift'),('k','M','initial','protected','flexible_entrants','shift')):
  assert int(x[a])==float(r[b])
 p,t,q,o=[float(x[f'p_{k}']) for k in ('expand','tie','restrict','opposite')]
 assert all(0<=v<=1 for v in (p,t,q,o)) and close(p+t+q,1)
 assert close(o,q if int(x['reference_shift'])>0 else p) and int(x['opposite_possible'])==int(o>0)
 x['p_two_draws_opposed']=2*p*q
with (D/'comparison.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
counts={}
for b in bounds():
 x,=[r for r in data if r['term']==b['term'] and r['scope']==b['scope'] and r['rule']=='uniform']
 v=float(x['p_restrict'])+(float(x['p_tie']) if b['j']==int(x['target']) else 0)
 assert b['p_ge_lower']-1e-12<=v<=b['p_ge_upper']+1e-12
 S,=[i for i in range(b['lo'],b['hi']+1) if close(tail(b['N'],i,b['U'],b['threshold']),v)]
 assert counts.setdefault((b['term'],b['j']),S)==S
print('12 rows verified. Implied counts consistent across scopes:',counts)
