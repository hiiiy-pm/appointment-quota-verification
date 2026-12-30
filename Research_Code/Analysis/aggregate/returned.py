"""Cross-cohort checks of aggregate estimates."""
import json
from pathlib import Path
import pandas as pd,numpy as np
from inputs import ROOT,OUTPUT,RESULTS
d=ROOT/'extension'/'observed'
s=json.loads((d/'status.json').read_text())
assert s['success'] and s['all_modules'] and s['current_matches']==12 and not s['warnings']
e,f,g=[pd.read_csv(d/(key+'.csv')) for key in ['external','later','history']]
assert (len(e),len(f),len(g))==(2,4,48)
assert set(e.term)=={'B','J'} and set(f.spec)=={'T10','V10','V26','T26'}
assert e.filter(like='_boundary_ties').eq(1).all().all()
def emit(name,rows):
    with (OUTPUT/'rows'/(name+'.tex')).open('w') as stream:
        for row in rows:print(' & '.join(map(str,row))+r' \\',file=stream)
for t in [e,f,g]:
    assert t.k.eq((t.n+9)//10).all() and not t.isna().any().any()
    for q in ['ranked_','equal_']:
        a,b,u,D,B,r=[t[q+v] for v in ('a','b','both_omit','at_risk','combined','disagreements')]
        assert (D==a+b-u).all() and (B==u+r).all() and (u<=np.minimum(a,b)).all()
        assert (D<=t.k).all() and (B>=D).all() and (r%2==0).all()
        if q=='equal_':assert (a==b).all() and (a==np.minimum(t.ranked_a,t.ranked_b)).all()
        t[q+'rate']=100*u/D
    t['expected']=t.ranked_a*t.ranked_b/t.k
    t['ratio']=t.ranked_both_omit/t.expected
emit('termcheck',[[v.term,v.modules,v.train_n,v.train_events,v.n,v.events,v.k,f'{v.L_auc:.3f}',f'{v.plus_auc:.3f}',f'{v.sub_auc:.3f}',v.L_hits,v.plus_hits,v.sub_hits] for v in e.itertuples()])
emit('latercheck',[[getattr(v,'term',getattr(v,'spec','')),v.ranked_a,v.ranked_b,v.ranked_at_risk,v.ranked_both_omit,f'{v.ranked_rate:.1f}',v.ranked_combined,v.equal_at_risk,v.equal_both_omit,f'{v.equal_rate:.1f}',v.equal_combined] for a in (e,f) for v in a.itertuples()])
ix=['pop','spec','source']
prior=pd.read_csv(ROOT/'aggregate/prior_counts.csv').set_index(ix)
perf=pd.read_csv(RESULTS/'main/performance.csv').query("cv=='G' and seed==0").set_index(ix)
lists=pd.read_csv(RESULTS/'main/lists.csv').query("cv=='G' and seed==0 and q==10").set_index(ix)
rows=[]
for (o,h),v in g.groupby(['old_order','drop_constant']):
    assert len(v)==12 and not v.duplicated(ix).any()
    assert (v.groupby(['pop','spec']).ranked_rate.nunique()==1).all()
    for z in v.itertuples():
        k=(z.pop,z.spec,z.source)
        for a,b,c in [(z.prior_auc_gap,z.auc,prior.loc[k,'auc']),(z.current_auc_gap,z.auc,perf.loc[k,'auc']),(z.current_hits_gap,z.hits,lists.loc[k,'hits']),(z.prior_hits_gap,z.hits,prior.loc[k,'hits'])]:
            assert abs(a-b+c)<1e-12
    if (o,h)==(0,0):assert v.current_auc_gap.eq(0).all() and v.current_hits_gap.eq(0).all()
    rows.append(['Earlier' if o else 'Current','Yes' if h else 'No',f'{v.current_auc_gap.abs().max():.6f}',v.current_hits_gap.min(),v.current_hits_gap.max(),f'{v.prior_auc_gap.abs().mean():.6f}',f'{v.prior_hits_gap.abs().mean():.2f}',f'{v.ranked_rate.min():.1f}',f'{v.ranked_rate.max():.1f}'])
emit('histcheck',rows)
for x,t in [('external',e),('later',f),('history',g)]:t.to_csv(OUTPUT/(x+'_checked.csv'),index=False)
