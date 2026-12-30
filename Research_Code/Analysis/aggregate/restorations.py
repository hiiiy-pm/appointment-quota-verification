"""Account for differences between two allocations under the same ranking."""
import pandas as pd
from inputs import ROOT,OUTPUT,RESULTS,table_path
keys=['pop','spec','cv']
a=pd.read_csv(ROOT/'validation/observed/point.csv').query('not omit_coverage')
b=pd.read_csv(table_path(RESULTS/'turnover/policies.csv')).query('rule=="as_ranked" and seed==0')
s=a.merge(b,on=keys,validate='one_to_one').sort_values(keys)
assert len(s)==len(a)==len(b)==16
assert (s.q==10).all() and (s.f==5).all() and (s.k==s.seats).all() and (s.L==s.baseline_cases).all()
assert (s.M==s[['LW_changed','W_changed']].min(axis=1)).all()
cols=['pop','spec','cv']
for m in ['LW','W']:
    assert (s[m+'_hits']==s['free_'+m+'_unprotected']).all()
    assert (s['equal_'+m+'_changes']==s.M).all()
    h=s['free_'+m+'_lost']
    e=s[m+'_changed']-s['free_'+m+'_changes']
    assert ((e>=0)&(e<=h)&(h<=s.offers)&(h-e<=s.k-s[m+'_changed']-s.offers+h)).all()
    s[m+'_entrants']=e
    s[m+'_original']=h-e
    cols+=['free_'+m+'_lost',m+'_entrants',m+'_original']
    print(m,'restored, displaced entrants, both groups',sum(h>0),sum(e>0),sum((e>0)&(h>e)))
s[cols].to_csv(OUTPUT/'restorations.csv',index=False)
with (OUTPUT/'rows/restorations.tex').open('w') as out:
    for pop,sp,cv,*values in s[cols].itertuples(index=False,name=None):
        row=['Full' if pop=='all' else 'Retained',sp+'/'+cv,*values]
        print(' & '.join(map(str,row))+chr(92)*2,file=out)

v=s.query('pop=="all" and spec=="T10" and cv=="S"').iloc[0]
rows=[['Original','L',0,0,0,v.L,v.L,0]]
for rule,mode in [('Flexible','free'),('Fixed','equal')]:
    for m in ['LW','W']:
        prefix=mode+'_'+m
        before=v[m+'_changed'] if mode=='free' else v.M
        after=v[prefix+'_changes']
        restored=v[prefix+'_lost']
        gain=v[prefix+'_gain']
        initial=v[prefix+'_unprotected']
        assert abs(v.L+gain-initial)<=restored
        assert 0<=before-after<=restored
        rows.append([rule,m,before,after,restored,initial,v.L+gain,f'{gain:+d}'])
assert rows[1][5]==rows[2][5]
with (OUTPUT/'rows/example.tex').open('w') as out:
    for row in rows:print(' & '.join(map(str,row))+chr(92)*2,file=out)
