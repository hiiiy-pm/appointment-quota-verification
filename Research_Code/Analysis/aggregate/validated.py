"""Consistency of the independent UPV policy estimates."""
import json,sys
import pandas as pd
import numpy as np
from inputs import ROOT,OUTPUT
v=ROOT/'validation'
sys.path.insert(0,str(v))
import run as runner
path=v/'observed'
s=json.loads((path/'status.json').read_text())
runner.ver=s['versions']
assert runner.digest() == "2131cbfa49966848a1c0ec366b4a6799bbc88afe136728fea9ea60217a37ff65"
assert s['complete'] and s['total']==s['completed']==24
assert s['reference_discrepancies']==0 and s['bootstrap']==2000
for name,ref in [('performance','main/performance'),('commitments','turnover/commitments')]:
    pd.testing.assert_frame_equal(pd.read_csv(v/(name+'.csv')),pd.read_csv(ROOT/'results'/(ref+'.csv')))
pd.testing.assert_frame_equal(pd.read_csv(v/'linked_checks.csv'),pd.read_csv(OUTPUT/'linked_checks.csv'),check_exact=False)
p,g,i,b=[pd.read_csv(path/(x+'.csv')) for x in ('point','grid','intervals','paired_fields')]
keys=['pop','spec','cv','omit_coverage']
assert [len(x) for x in [p,g,i,b]]==[24,936,264,8]
assert p.duplicated(keys).sum()==0 and p.omit_coverage.sum()==8
for _,row in p[~p.omit_coverage].iterrows():
    assert not runner.check((row['pop'],row.spec,row.cv),row,[row.auc_L,row.auc_LW,row.auc_W])
assert not i.duplicated(keys+['metric']).any() and set(i.metric)==set(runner.metrics)
assert (i.valid==2000).all() and (i.draws==2000).all() and (i.low<=i.high).all()
assert not g.duplicated(keys+['q','f']).any()
comb={(q,f) for q in (5,10,15,20) for f in range(min(q,10)+1)}
assert all(set(zip(d.q,d.f))==comb for _,d in g.groupby(keys))
ix=p.set_index(keys).sort_index()
base=g.query('q==10 and f==5').set_index(keys).sort_index()
pd.testing.assert_frame_equal(base[ix.columns[:-3]],ix.iloc[:,:-3],check_dtype=False)
assert g.loc[~((g.q==10) & (g.f==5)),['auc_L','auc_LW','auc_W']].isna().all().all()
pd.testing.assert_frame_equal(base[ix.columns[-3:]],ix.iloc[:,-3:])
for name,block in i.groupby('metric'):
    assert block.set_index(keys).estimate.sort_index().equals(ix[name])
n=g['pop'].map({'all':20264,'refit':18371})
assert ((g.q*n+99)//100==g.k).all() and ((g.f*n+99)//100==g.offers).all()
assert (g.margin==g.k-g.M-g.offers).all()
bad=g.margin<0
assert bad.sum()==94 and g.loc[~g.omit_coverage,'margin'].lt(0).sum()==55
for col in g.columns:
    if col.startswith('equal_'): assert (g[col].isna()==bad).all()
    elif not col.startswith('auc_'): assert g[col].notna().all()
for rule in ['free','equal']:
    d=g[~bad] if rule=='equal' else g
    def a(k):return d[rule+'_'+k]
    assert (a('LW_gain')-a('W_gain')==a('LW_minus_W')).all()
    assert (a('LW_changes')-a('W_changes')==a('changes_LW_minus_W')).all()
    assert (a('LW_lost')+a('W_lost')-a('joint')==a('affected')).all()
    assert (a('joint')<=a('affected')).all() and (a('affected')<=d.offers).all()
    for src in ['LW','W']:
        assert (a(src+'_changes')<=d.k-d.offers).all()
        if rule=='equal': assert (a(src+'_changes')==d.M).all()
assert not b.duplicated(['pop','family','cv']).any() and (b.low<=b.high).all()
def label(pop):return 'Full' if pop=='all' else 'Retained'
def show(r):
    return f'{int(r.estimate)} [{r.low:.1f}, {r.high:.1f}]'.replace('-0.0,','0.0,')
def emit(stem,rows):
    with (OUTPUT/'rows'/(stem+'.tex')).open('w',encoding='utf-8') as f:
        for row in rows:print(' & '.join(map(str,row))+r' \\',file=f)
ci=i.set_index(keys+['metric'])
for omit,stem in [(False,'policyaudit'),(True,'noannual')]:
    rows=[]
    for key in ix.index:
        pop,spec,cv,flag=key
        if flag!=omit:continue
        row=[label(pop),spec+'/'+cv]
        for m in ['free_LW_gain','free_LW_minus_W','free_changes_LW_minus_W','equal_LW_minus_W']:
            row.append(show(ci.loc[key+(m,)]))
        rows.append(row)
    emit(stem,rows)
rows=[]
for r in b.sort_values(['pop','family','cv']).itertuples():
    a1,a2=[ix.loc[(r.pop,r.family+k,r.cv,False),'free_LW_gain'] for k in ['10','26']]
    assert a2-a1==r.estimate
    rows.append([label(r.pop),r.family+'/'+r.cv,a1,a2,show(r)])
emit('loadpairs',rows)
rows=[]
for (q,f),block in g.groupby(['q','f']):
    row=[q,f]
    for omit in [False,True]:
        d=block[block.omit_coverage==omit]
        same=(d.free_LW_unprotected-d.free_W_unprotected)*d.free_LW_minus_W>0
        row.extend([sum(d.margin<0),sum(d.free_LW_gain>0),sum(d.free_LW_minus_W>0),sum(d.free_LW_minus_W<0),sum(same),sum(same&(d.free_joint>0))])
    rows.append(row)
emit('gridaudit',rows)

# At q=5 the original list equals the top 5% used as offer holders at q=10.
first=g.query('not omit_coverage and q==5 and f==0')
locked=pd.read_csv(v/'commitments.csv').query('seed==0')
audit=locked.merge(first,on=['pop','spec','cv'],validate='many_to_one')
assert len(audit)==32 and (audit.L==audit.first_hits).all()
interior=(g.f>0)&(g.f<g.q)
assert interior.sum()==792 and (bad&interior).sum()==46
assert (bad&(g.q==g.f)).sum()==48 and not (bad&(g.f==0)).any()
summary=g.assign(infeasible=bad,policy=np.select([g.f==0,g.f==g.q],['none','all'],default='partial'))
summary.groupby(['omit_coverage','policy']).infeasible.agg(['size','sum']).to_csv(OUTPUT/'grid_endpoints.csv')

# Joint and affected counts are paired within draws. Their marginal
# quantiles cannot be divided to construct a ratio interval.
rows=[]
for key,r in p.set_index(keys).sort_index(level=[3,0,1,2]).iterrows():
    pop,spec,cv,omit=key
    row=['Reduced' if omit else 'Reference',label(pop),spec+'/'+cv,int(r.offers)]
    for rule in ['free','equal']:
        for kind in ['joint','affected']:
            metric=rule+'_'+kind
            vrow=ci.loc[key+(metric,)]
            assert vrow.estimate==r[metric] and vrow.valid==2000
            row.append(show(vrow))
    rows.append(row)
emit('bookingcounts',rows)
summary=[]
base=p[~p.omit_coverage]
sets={'reference':base,'without_VG':base[~((base.cv=='G')&base.spec.str.startswith('V'))],
      'ten_fields':base[base.spec.str.endswith('10')],'no_coverage':p[p.omit_coverage]}
for sample,d in sets.items():
    for rule in ['free','equal']:
        joint=d[rule+'_joint']
        pct=100*joint/d.offers
        lo=i[i.metric==rule+'_joint']
        matched=d[keys].merge(lo,on=keys,validate='one_to_one')
        assert len(matched)==len(d)
        summary.append(dict(sample=sample,rule=rule,n=len(d),any_joint=int(sum(joint>0)),minimum_pct=pct.min(),median_pct=pct.median(),maximum_pct=pct.max(),lower_above_zero=int(sum(matched.low>0))))
pd.DataFrame(summary).to_csv(OUTPUT/'booking_summary.csv',index=False)
