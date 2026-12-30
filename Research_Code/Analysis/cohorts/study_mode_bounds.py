"""Conservative bounds for protected score-order lists. No individual data."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
def rows(f):
 with (root/f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def key(r):return r['pop'],r['spec'],r['cv']
L={key(r)+(r['source'],int(r['q'])):r for r in rows('results/main/lists.csv') if r['seed']=='0'}
out=[]
for g in rows('validation/observed/grid.csv'):
 if (g['omit_coverage'],g['q'],g['f'])!=('False','10','5'):continue
 t=key(g)
 base=int(L[t+('L',10)]['pt_seats'])
 held=int(L[t+('L',5)]['pt_seats'])
 for m in ['LW','W']:
  a=L[t+(m,10)]
  assert int(a['hits'])==int(g['free_'+m+'_unprotected'])
  p=int(a['pt_seats']); h=int(a['pt_hits']); d=int(g['free_'+m+'_lost'])
  low=max(held,p-d);high=min(p+d,p+held,566 if t[0]=='all' else 345)
  out.append(dict(zip(['population','fields','fold','proposal','original_PT','booked_PT','raw_PT','raw_PT_cases','raw_PT_other','restored_total','protected_PT_lower','protected_PT_upper','net_lower','net_upper'],[*t,m,base,held,p,h,p-h,d,low,high,low-base,high-base])))
assert len(out)==32
with (root/'study_mode_bounds.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
