"""Exploratory outcome and overlap bounds."""
from inputs import ROOT, RESULTS, OUTPUT, table_path
import csv
import pandas as pd
def bounds(k,n,a,b,u,x,y):
    # Among k original students, n have an attribute. Of the a and b
    # removals (intersection u), x and y respectively have that attribute.
    z0=max(0,x-a+u,y-b+u,x+y-n)
    z1=min(u,x,y,k-a-b+u-n+x+y)
    feasible=[]
    for z in range(u+1):
        if 0<=x-z<=a-u and 0<=y-z<=b-u and 0<=n-x-y+z<=k-a-b+u:
            feasible.append(z)
    assert feasible and feasible==list(range(z0,z1+1))
    return z0,z1

def emit(name,rows):
    with (OUTPUT/'rows'/(name+'.tex')).open('w') as f:
        for r in rows: print(' & '.join(map(str,r))+r' \\',file=f)
def read(n):return pd.read_csv(table_path(RESULTS/'turnover'/(n+'.csv')))
t=read('policies')
c=read('commitments').set_index(['pop','spec','cv','seed','source'])
out=[]; rows=[];limits=[]
for v in t.itertuples():
    k,a,b,U,u=v.seats,v.LW_changed,v.W_changed,v.jointly_omitted_students,v.jointly_omitted_cases
    S=a+b-2*U;s=v.LW_out+v.W_out-2*u
    assert 0<=u<=U and 0<=s<=S and 0<U+S<=k and U*S*(u+s)>0
    assert 0<=v.baseline_cases-u-s<=k-U-S
    g=100*(u/U-s/S)
    label=['Full' if v.pop=='all' else 'Retained',v.spec+'/'+v.cv]
    entry=dict(pop=v.pop,spec=v.spec,cv=v.cv,seed=v.seed,rule=v.rule,U=U,u=u,S=S,s=s,
       gap_pp=g,pct_original=100*U/k,pct_affected=100*U/(U+S),pct_affected_cases=100*u/(u+s),
       pct_original_cases=100*u/v.baseline_cases)
    if v.seed==0 and v.rule=='as_ranked':
        rows.append([*label,f'{u}/{U}',f'{100*u/U:.1f}',f'{s}/{S}',f'{100*s/S:.1f}',f'{g:.1f}',f'{100*U/k:.1f}',f'{100*u/(u+s):.1f}'])
    if v.rule=='matched_100':
        l,w=[c.loc[(v.pop,v.spec,v.cv,v.seed,q)] for q in ['LW','W']]
        assert l['first']==w['first'] and l.first_hits==w.first_hits and a==b==l.M==w.M
        x,y=int(l.matched_lost),int(w.matched_lost)
        C=bounds(v.baseline_cases,l.first_hits,v.LW_out,v.W_out,u,l.restored_cases,w.restored_cases)
        N=bounds(k-v.baseline_cases,l['first']-l.first_hits,a-v.LW_out,b-v.W_out,U-u,x-l.restored_cases,y-w.restored_cases)
        lo,hi=C[0]+N[0],C[1]+N[1]
        assert 0<=lo<=hi<=min(x,y,U)
        entry.update(first_joint_min=lo,first_joint_max=hi,first_union_min=x+y-hi,first_union_max=x+y-lo)
        if v.seed==0:limits.append([*label,U,x,y,lo,hi,x+y-hi,x+y-lo])
    out.append(entry)
d=pd.DataFrame(out)
assert len(d)==560 and not d.duplicated(['pop','spec','cv','seed','rule']).any()
d.to_csv(OUTPUT/'review_outcomes.csv',index=False)
emit('outcomereview',rows);emit('commitbounds',limits)
v=d.assign(sample=d.seed.gt(0).map({True:'refit',False:'primary'})).groupby(['sample','rule'])
v.agg(n=('gap_pp','size'),negative=('gap_pp',lambda x:(x<0).sum()),minimum=('gap_pp','min'),maximum=('gap_pp','max')).to_csv(OUTPUT/'review_ranges.csv')
ext=[]
for z in pd.read_csv(ROOT/'extension/observed/external.csv').itertuples():
    x=z.L_hits+z.ranked_enter_plus-z.plus_hits;y=z.L_hits+z.ranked_enter_sub-z.sub_hits
    U=z.ranked_both_omit; S=z.ranked_at_risk-U
    lo,hi=bounds(z.k,z.L_hits,z.ranked_a,z.ranked_b,U,x,y)
    ext.append(dict(term=z.term,minimum=lo,maximum=hi,gap_min_pp=100*(lo/U-(x+y-2*lo)/S),
        gap_max_pp=100*(hi/U-(x+y-2*hi)/S)))
pd.DataFrame(ext).to_csv(OUTPUT/'external_identification.csv',index=False)

import json
folder=ROOT/'crosscheck'
status=json.loads((folder/'status.json').read_text())
assert status['success'] and all(v['matched'] for v in status['steps'].values())
uk=pd.read_csv(folder/'OULAD.csv')
es=pd.read_csv(folder/'UPV.csv')
assert len(uk)==4 and len(es)==32
for data in (uk,es):
    assert (data.gap_pp-100*(data.u/data.U-data.s/data.S)).abs().max()<1e-9
    assert ((data.u<=data.U)&(data.s<=data.S)&(data.gap_pp<0)).all()
ukrows=[]
old=pd.read_csv(ROOT/'extension/observed/external.csv').set_index('term')
assert not uk.duplicated(['term','rule']).any()
for h in uk.itertuples():
    v=old.loc[h.term]
    prefix='ranked_' if h.rule=='as_ranked' else 'equal_'
    assert h.U==v[prefix+'both_omit'] and h.U+h.S==v[prefix+'at_risk']
    if h.rule=='as_ranked':
        assert 2*h.u+h.s==2*v.L_hits+v.ranked_enter_plus+v.ranked_enter_sub-v.plus_hits-v.sub_hits
        q=next(z for z in ext if z['term']==h.term)
        assert q['minimum']<=h.u<=q['maximum']
    ukrows.append([h.term,'Ranked' if h.rule=='as_ranked' else 'Equal',f'{h.u}/{h.U}',f'{100*h.u/h.U:.1f}',f'{h.s}/{h.S}',f'{100*h.s/h.S:.1f}',f'{h.gap_pp:.2f}'])
emit('ukwithdraw',ukrows)
es['seed']=0
keys=['pop','spec','cv','seed','rule']
m=es.merge(d,on=keys,validate='one_to_one',suffixes=('','_old'))
assert len(m)==32 and all((m[k]==m[k+'_old']).all() for k in ['U','u','S','s'])
assert (m.first_LW+m.first_W-m.first_joint==m.first_union).all()
assert (m.first_joint<=m[['first_LW','first_W']].min(axis=1)).all()
m['missed_first_pct']=100*m.first_joint/m.first_union.where(m.first_union>0)
ok=m.first_union>0
assert ok.sum()==31 and (m.loc[ok,'missed_first_pct']<m.loc[ok,'pct_affected_cases']).all()
assert (m.pct_affected_cases<m.pct_affected).all()
for v in m.itertuples():
    for tag in ['LW','W']:
        x=c.loc[(v.pop,v.spec,v.cv,0,tag)]
        assert getattr(v,'first_'+tag)==x['matched_lost' if v.rule=='matched_100' else 'natural_lost']
    if v.rule=='matched_100':
        assert v.first_joint_min<=v.first_joint<=v.first_joint_max
        assert v.first_union_min<=v.first_union<=v.first_union_max
m.to_csv(OUTPUT/'linked_checks.csv',index=False,lineterminator='\n')
pair=m.set_index(['pop','spec','cv','rule'])
ab=[]
for (pop,sp,cv),g in m.groupby(['pop','spec','cv']):
    row=['Full' if pop=='all' else 'Retained',sp+'/'+cv]
    for rule in ['as_ranked','matched_100']:
        v=pair.loc[pop,sp,cv,rule]
        row.extend([int(v.first_joint),int(v.first_union),f'{v.missed_first_pct:.1f}' if v.first_union else 'NA'])
    ab.append(row)
emit('linkedfirst',ab)

baseline=c.reset_index().query("seed==0 and source=='LW'")
f=m.merge(baseline[['pop','spec','cv','seed','first','seats','first_hits','baseline_cases']],
          on=['pop','spec','cv','seed'],validate='many_to_one')
assert len(f)==32
f['D']=f.U+f.S
f['later']=f.seats-f['first']
f['exposed_later']=f.D-f.first_union
assert f.later.min()>=100 and f['first'].min()>=100
f['per_swap']=f.exposed_later/f.later-f.first_union/f['first']
f['expected_100']=f.first_union+100*f.per_swap
f['uniform']=f.D*f['first']/f.seats
f['case_standardised']=(f.u+f.s)*f.first_hits/f.baseline_cases+(f.D-f.u-f.s)*(f['first']-f.first_hits)/(f.seats-f.baseline_cases)
assert (f.first_union+f['first']*f.later/f.seats*f.per_swap-f.uniform).abs().max()<1e-9
for col in ('expected_100','case_standardised','uniform'):
    assert ((f[col]>=0)&(f[col]<=f.D)&(f[col]<=f['first'])).all()
f.to_csv(OUTPUT/'offer_order.csv',index=False)
p5=[]
for key,g in f.groupby(['pop','spec','cv']):
    row=['Full' if key[0]=='all' else 'Retained',key[1]+'/'+key[2]]
    for method in ['as_ranked','matched_100']:
        v=g.loc[g.rule==method].iloc[0]
        row.extend([int(v.first_union),f'{v.expected_100:.1f}',f'{v.case_standardised:.1f}'])
    p5.append(row)
emit('offerorder',p5)

idx=['pop','spec','cv','seed']
z=c.reset_index()
a,b=[z[z.source==tag].set_index(idx).sort_index() for tag in ['LW','W']]
assert a.index.equals(b.index) and len(a)==56
assert a[['first','first_hits','baseline_cases','seats']].equals(b[['first','first_hits','baseline_cases','seats']])
choices=a[['first','first_hits','baseline_cases','seats']].copy()
for tag,v in [('LW',a),('W',b)]:
    choices[tag+'_changes']=v.protected_changes
    choices[tag+'_gain']=v.protected_hits-v.baseline_cases
    assert ((v.protected_changes>0)&(v.protected_changes<=v.seats-v['first'])).all()
    assert (choices[tag+'_gain'].abs()<=v.protected_changes).all()
    choices[tag+'_per100']=100*choices[tag+'_gain']/v.protected_changes
choices=choices.reset_index()
choices['vg_group']=choices.spec.str.startswith('V')&choices.cv.eq('G')
choices.to_csv(OUTPUT/'protected_options.csv',index=False)
tab=[]
for v in choices.query('seed==0').itertuples():
    tab.append(['Full' if v.pop=='all' else 'Retained',v.spec+'/'+v.cv,v.baseline_cases,v.LW_changes,v.LW_gain,f'{v.LW_per100:.1f}',v.W_changes,v.W_gain,f'{v.W_per100:.1f}'])
emit('protectedoptions',tab)
summary=[]
for label,g in [('Reference',choices[choices.seed==0]),('Excluding V/G',choices[(choices.seed==0)&~choices.vg_group]),('Shuffled',choices[choices.seed>0]),('Shuffled T10/S',choices[(choices.seed>0)&~choices.vg_group])]:
    summary.append([label,len(g),int((g.LW_changes<g.W_changes).sum()),int((g.LW_gain>g.W_gain).sum()),int((g.W_gain>0).sum())]+[int((100*g.LW_gain>r*g.LW_changes).sum()) for r in (0,5,10)])
emit('protectedsummary',summary)

# Conditional distribution when h booked and h unbooked list members
# independently exchange status. All three lists remain fixed.
import numpy as np
from scipy.stats import hypergeom
def exchange(k,F,U,J,h):
    assert 0<=J<=min(F,U) and 0<=U-J<=k-F and 0<=h<=min(F,k-F)
    x=np.arange(h+1)
    a=hypergeom.pmf(x,F,J,h)
    b=hypergeom.pmf(x,k-F,U-J,h)
    mass=np.convolve(a[::-1],b)
    support=J+np.arange(-h,h+1)
    assert abs(mass.sum()-1)<1e-10
    assert mass[(support<0)|(support>min(F,U))].sum()<1e-12
    mu=J+h*((U-J)/(k-F)-J/F)
    assert abs(mass@support-mu)<1e-9
    lo,hi=support[np.searchsorted(mass.cumsum(),[.025,.975])]
    return mu,lo,hi
rows=[]; checks=[]
for key,g0 in f.groupby(['pop','spec','cv']):
    row=['Full' if key[0]=='all' else 'Retained',key[1]+'/'+key[2]]
    for rule in ['as_ranked','matched_100']:
        z=g0.loc[g0.rule==rule].iloc[0]
        k,F,U,J=map(int,[z.seats,z['first'],z.U,z.first_joint])
        assert exchange(k,F,U,J,0)==(J,J,J)
        mu,lo,hi=exchange(k,F,U,J,100)
        assert mu<=z.expected_100
        checks.append([*key,rule,k,F,U,J,mu,lo,hi,mu-J])
        row.extend([J,f'{mu:.1f}',int(lo),int(hi)])
    rows.append(row)
emit('jointexchange',rows)
ex=pd.DataFrame(checks,columns=['pop','spec','cv','rule','k','F','U','J','mean','low','high','difference'])
ex.to_csv(OUTPUT/'joint_exchange.csv',index=False)
assert len(ex)==32 and (ex.difference>0).all()
