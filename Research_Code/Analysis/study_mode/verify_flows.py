"""Verify archived counts against the historical grid and regenerate summary.csv."""
import pandas as pd,json
from pathlib import Path
root=Path(__file__).resolve().parent
x=pd.read_csv(root/'flows.csv')
s=json.loads((root/'status.json').read_text())
assert s['complete'] and s['rows']==len(x)==496 and s['designs']==16
assert x.columns.tolist()=='pop spec fold f proposal step mode n before after added removed net'.split()
assert not x.isna().any().any() and not x.duplicated(x.columns[:7].tolist()).any()
assert (x.after-x.before==x.net).all() and (x.added-x.removed==x.net).all()
assert (x[['before','after','added','removed']]>=0).all().all() and (x.removed<=x.before).all() and (x.added+x.before<=x.n).all()
grid=pd.read_csv(root/'grid.csv').query('q==10 and f in [5,7] and not omit_coverage').set_index(['pop','spec','cv','f'])
zero=pd.read_csv(root/'grid.csv').query('q==10 and f==0 and not omit_coverage').set_index(['pop','spec','cv'])
bounds=pd.read_csv(root/'study_mode_bounds.csv').set_index(['population','fields','fold','proposal'])
assert (root/'grid.csv').read_bytes()==(root.parent/'validation/observed/grid.csv').read_bytes()
assert (root/'study_mode_bounds.csv').read_bytes()==(root.parent/'study_mode_bounds.csv').read_bytes()
k=['pop','spec','fold','f','proposal']
assert len(x.groupby(k))==64
for key,d in x.groupby(k):
 p,t,c,f,m=key
 g=grid.loc[p,t,c,f]
 b=bounds.loc[p,t,c,m]
 steps={'update','combined','protection'}|({'target'} if g.margin>=0 else set())
 assert set(d.step)==steps and set(d['mode'])=={'PT','FT'} and len(d)==2*len(steps)
 for mode,z in d.groupby('mode'):
  assert (z.n==dict(all=dict(PT=566,FT=19698),refit=dict(PT=345,FT=18026))[p][mode]).all()
  z=z.set_index('step');u,r,h=[z.loc[j] for j in ['update','protection','combined']]
  assert u.before==h.before and u.after==r.before and r.after==h.after
  if 'target' in steps:assert z.loc['target','before']==h.after
  if mode=='PT':
   assert u.before==b.original_PT and u.after==b.raw_PT
   if f==5:assert b.protected_PT_lower<=h.after<=b.protected_PT_upper
 for step,v in d.groupby('step'):
  assert v.before.sum()==v.after.sum()==g.k and v.net.sum()==0
  a='free_'+m+'_'
  n={'combined':g[a+'changes'],'protection':g[a+'lost'],'target':abs(g.M-g[a+'changes']),'update':zero.loc[p,t,c][a+'changes']}[step]
  if n is not None:assert v.added.sum()==v.removed.sum()==n
u=x[x.step=='update'].drop(columns='f')
assert len(u.drop_duplicates())==64
pt=x[x['mode']=='PT']
wide=pt.pivot(index=k,columns='step',values='net')
assert (wide['combined']*wide['update']>=0).all()
assert (wide['combined']==0).sum()==1
assert (wide.query('f==5 and protection<0')['combined']>0).all()
rows=[]
for label,y in [('all designs',pt),('excluding V/G',pt[~(pt.spec.str.startswith('V')&(pt.fold=='G'))])]:
 for key,d in y.groupby(['f','proposal','step']):
  rows.append([label,*key,len(d),sum(d.net>0),sum(d.net==0),sum(d.net<0),sum((d.net==0)&(d.added>0)),d.net.min(),d.net.max()])
pd.DataFrame(rows,columns='subset f proposal step count up same down same_with_turnover low high'.split()).to_csv(root/'summary.csv',index=False)
print('Verified',len(x),'rows and',len(rows),'summary rows')
