"""Feasibility bounds under fixed rankings."""
from inputs import ROOT, RESULTS, OUTPUT, table_path
import csv
import pandas as pd
a=pd.read_csv(table_path(RESULTS/'turnover/commitments.csv')).query('seed==0')
b=pd.read_csv(ROOT/'extension/observed/external.csv')
rows=[]
def add(label,n,k,m,f):
    assert k==(n+9)//10 and f==(n+19)//20
    assert 0<=m<=min(k,n-k)
    cap=k-m
    assert cap+m==k and cap+1+m>k
    small=(45*n+999)//1000
    rows.append(dict(setting=label,n=n,k=k,M=m,max_offers=cap,pct_list=100*cap/k,
        offers_45=small,margin_45=cap-small,offers_50=f,margin_50=cap-f))
for (pop,spec,cv),g in a.groupby(['pop','spec','cv']):
    assert len(g)==2 and g.M.nunique()==g.seats.nunique()==g['first'].nunique()==1
    add(('Full ' if pop=='all' else 'Retained ')+spec+'/'+cv,
        20264 if pop=='all' else 18371,int(g.seats.iloc[0]),int(g.M.iloc[0]),int(g['first'].iloc[0]))
for v in b.itertuples():
    assert v.equal_a==v.equal_b==min(v.ranked_a,v.ranked_b)
    add('UK '+v.term,v.n,v.k,v.equal_a,(v.n+19)//20)
d=pd.DataFrame(rows)
assert len(d)==18 and (d.margin_45>=0).all() and (d.margin_50>=0).sum()==16
d.to_csv(OUTPUT/'offer_limits.csv',index=False)
with (OUTPUT/'rows'/'offerlimits.tex').open('w') as f:
    for name in ['Full T10/S','UK B','UK J']:
        z=d.set_index('setting').loc[name]
        print(' & '.join([name]+[str(int(z[q])) for q in ['k','M','max_offers','offers_45','margin_45','offers_50','margin_50']])+r' \\',file=f)
