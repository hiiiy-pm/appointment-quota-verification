from pathlib import Path
import pandas as pd
import csv
root=Path(__file__).resolve().parents[1]
s=root/'stress'
o=root/'output'
a=pd.read_csv(s/'stress_results.csv')
assert (s/'point.csv').read_bytes()==(root/'validation/observed/point.csv').read_bytes()
b=pd.read_csv(s/'point.csv')
assert len(a)==104 and not a.duplicated(['pop','cv','scenario','seed']).any()
assert (a.margin==a.k-a.offers-a.M).all()
bad=a.margin<0
assert bad.sum()==8 and bad.equals(a.scenario.str.startswith('monthly'))
for c in a:
    if c.startswith('equal_'):assert a[c].isna().equals(bad)
    else: assert not a[c].isna().any()
for m,d in [('free_',a),('equal_',a[~bad])]:
    assert (d[m+'joint']+d[m+'affected']==d[m+'LW_lost']+d[m+'W_lost']).all()
    assert (d[m+'LW_gain']-d[m+'W_gain']==d[m+'LW_minus_W']).all()
    assert (d[m+'LW_changes']-d[m+'W_changes']==d[m+'changes_LW_minus_W']).all()
    assert (d[m+'joint']<=d[m+'affected']).all() and (d[m+'affected']<=d.offers).all()
assert (a.reference_bookings_replaced.gt(0)==a.scenario.str.endswith('rebuilt')).all()
out=[[],[],[]]
def stats(x):return f'{x.median():g} ({x.min():g}--{x.max():g})'
for p in ['all','refit']:
 for v in 'SG':
    label=('Full' if p=='all' else 'Retained')+'/'+v
    x=a[(a['pop']==p)&(a.cv==v)]
    ref=b[(b['pop']==p)&(b.cv==v)]
    def base(spec,omit=False):return ref[(ref.spec==spec)&(ref.omit_coverage==omit)].iloc[0]
    z=x[x.seed==0].set_index('scenario')
    r=z.loc['reference']
    for k,f in [('reference',base('T10')),('no_coverage_rebuilt',base('T10',True))]:
        assert all(z.at[k,c]==f[c] for c in z.columns.intersection(b.columns))
    for c in ['k','offers','L']:assert x[~x.scenario.str.endswith('rebuilt')][c].eq(r[c]).all()
    t=z.loc['T26_fixed']
    y=base('T26')
    for tag in ['LW','W']:assert t['free_'+tag+'_unprotected']==y['free_'+tag+'_unprotected']
    out[0].append([label,r.offers,*[int(h[c]) for c in ['free_joint','free_affected','equal_joint'] for h in [r,t,y]]])
    for n,j in [('no_coverage','Coverage removed'),('monthly_only','Monthly only')]:
        for suffix in ['fixed','rebuilt']:
            h=z.loc[n+'_'+suffix]
            out[1].append([label,j,suffix,h.reference_bookings_replaced,h.free_joint,h.free_affected,h.L,h.free_LW_gain,h.margin])
    for n,j in [('L_refits_only','Two L refits'),('updates_refit_fixed','LW and W')]:
        h=x[x.scenario==n]
        assert sorted(h.seed)==list(range(1,11))
        out[2].append([label,j,stats(h.free_joint),stats(h.free_affected)])
heads=['Group,Offers,J10,Jchange,J26,A10,Achange,A26,E10,Echange,E26','Group,Fields,Register,Replaced,Joint,Affected,L cases,LW gain,Margin','Group,Proposals,Joint,Affected']
for i,rows in enumerate(out,1):
    with open(o/f'tables/Table_W{i}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(heads[i-1].split(','));w.writerows(rows)
    with open(o/f'rows/w{i}.tex','w') as f:
        for row in rows:print(' & '.join(map(str,row))+chr(92)*2,file=f)
print('104 rows verified. W1-W3 generated.')


# Both rules protect exactly the same bookings and use one proposal order.
# Entrants and unbooked incumbents are each selected in prefix order.
rows=[]
for regime,data in [('Reference',b[~b.omit_coverage]),('Switch',a[a.scenario=='T26_fixed'])]:
 for _,r in data.iterrows():
    for tag in ['LW','W']:
        f='free_'+tag
        e='equal_'+tag
        assert r.margin>=0 and r[e+'_changes']==r.M
        z=int(r.M-r[f+'_changes'])
        c=int(r.L+r[f+'_gain'])
        h=int(r.L+r[e+'_gain'])
        assert abs(h-c)<=abs(z)
        rows.append([regime,('Full' if r['pop']=='all' else 'Retained')+'/'+r.cv,r.get('spec','T10 to T26'),tag,int(r[f+'_changes']),int(r.M),z,c,h,h-c])
q=pd.DataFrame(rows,columns=['Scenario','Group','Design','List','Flexible entrants','Fixed entrants','Shift','Flexible cases','Fixed cases','Difference'])
q.to_csv(o/'policy_contrasts.csv',index=False,lineterminator='\n')
ref=q[q.Scenario=='Reference']
z=ref[(ref.Shift!=0)&(ref.Difference==0)]
assert len(ref)==32 and len(z)==9 and len(ref[ref.Shift!=0])==28
assert (z.Shift.abs().min(),z.Shift.abs().max())==(1,60)
assert len(z[~(z.Design.str.startswith('V')&z.Group.str.endswith('/G'))])==7
w=q[q.Scenario=='Switch'].drop(columns=['Scenario','Design']).copy()
assert len(w)==8
w.columns=['Group','List','Free new','Fixed new','Shift','Free cases','Fixed cases','Case diff.']
for col in ['Shift','Case diff.']:w[col]=w[col].map(lambda x:f'{x:+d}' if x else '0')
w.to_csv(o/'tables/Table_4.csv',index=False,encoding='utf-8-sig')
print('Switch counts and 40 within-proposal comparisons verified.')
