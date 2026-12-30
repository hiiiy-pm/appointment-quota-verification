"""Descriptive post hoc comparisons over positive partial reservation levels."""
from inputs import ROOT,OUTPUT
import pandas as pd
g=pd.read_csv(ROOT/'validation/observed/grid.csv')
keys=['pop','spec','cv','omit_coverage','q']
assert len(g)==936 and not g.duplicated(keys+['f']).any()
x=g.loc[(g.f>0)&(g.f<g.q)].copy()
assert len(x)==792
assert (x.free_LW_gain-x.free_W_gain==x.free_LW_minus_W).all()
assert (x.free_LW_changes-x.free_W_changes==x.free_changes_LW_minus_W).all()
x['gain_L']=x.free_LW_gain
x['gain_W']=x.free_LW_minus_W
x['fewer_than_W']=-x.free_changes_LW_minus_W
cols=['gain_L','gain_W','fewer_than_W']
assert not x[cols].isna().any().any()
for key,d in x.groupby(keys):
    assert sorted(d.f)==list(range(1,min(11,key[-1])))
mins=x.groupby(keys)[cols].min().reset_index()
assert len(mins)==96
mins.to_csv(OUTPUT/'minimum_contrasts.csv',index=False)
def summary(d):
    t=d[cols]>0
    return list(t.sum())+[t.iloc[:,1:].all(axis=1).sum(),t.all(axis=1).sum(),(d[cols]>=0).all(axis=1).sum()]
def write(file,rows):
    with (OUTPUT/'rows'/(file+'.tex')).open('w') as f:
        for row in rows:print(' & '.join(map(str,row))+chr(92)*2,file=f)
a=mins.query('q==10 and not omit_coverage')
b=x.query('q==10 and f==5 and not omit_coverage')
assert summary(a)==[11,9,12,7,3,7] and summary(b)==[13,16,16,16,13,14]
rows=[]
for r in a.itertuples():
    rows.append(['Full' if r.pop=='all' else 'Retained',r.spec+'/'+r.cv,r.gain_L,r.gain_W,r.fewer_than_W])
write('minima',rows)
rows=[]
for q,d in mins.groupby('q'):
    base=d[~d.omit_coverage]
    clean=base[~(base.spec.str.startswith('V')&(base.cv=='G'))]
    for lab,y in [('Reference',base),('Exclusions',clean),('Reduced',d[d.omit_coverage])]:
        rows.append([q,lab,len(y),min(q-1,10),*summary(y)])
write('consistency',rows)
