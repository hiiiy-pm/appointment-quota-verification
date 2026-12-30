"""Exact rank-band differences from nested simulated reservations in the UPV grid."""
from inputs import ROOT, OUTPUT
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from plots import save_figure

g=pd.read_csv(ROOT/'validation/observed/grid.csv')
keys=['q','omit_coverage','pop','spec','cv']
rows=[]
for key,x in g.groupby(keys):
    d=x.sort_values('f').query('margin>=0')
    assert d.f.tolist()==list(range(len(d)))
    assert all(d[c].nunique()==1 for c in ['k','M','L','free_LW_unprotected','free_W_unprotected','equal_LW_unprotected','equal_W_unprotected'])
    f0=0
    for a,b in zip(d.itertuples(),d.iloc[1:].itertuples()):
        n=b.offers-a.offers
        assert a.offers==f0 and n>0
        f0=b.offers
        r=dict(zip(keys,key),end=b.f,first_rank=a.offers+1,last_rank=b.offers,size=n)
        for rule in ['equal','free']:
            for what in ['joint','affected','LW_lost','W_lost']:
                k=rule+'_'+what
                v=getattr(b,k)-getattr(a,k)
                assert 0<=v<=n and v==int(v)
                r[k]=int(v)
            assert r[rule+'_joint']<=r[rule+'_affected']
            assert r[rule+'_LW_lost']+r[rule+'_W_lost']-r[rule+'_joint']==r[rule+'_affected']
            r[rule+'_pct']=100*r[rule+'_joint']/n
        rows.append(r)
bands=pd.DataFrame(rows)
assert len(bands)==746
bands.to_csv(OUTPUT/'all_offer_bands.csv',index=False)
limit=bands.groupby(keys).end.max().groupby('q').min().to_dict()
assert limit=={5:3,10:6,15:9,20:10}
s=bands[bands.end<=bands.q.map(limit)]
assert len(s)==28*24
figdata=s.query('q==10 and not omit_coverage')
figdata.to_csv(OUTPUT/'Figure_T1.csv',index=False)
def emit(k,rows):
    with (OUTPUT/'rows'/(k+'.tex')).open('w') as f:
        for row in rows:print(' & '.join(map(str,row))+r' \\',file=f)
fmt=lambda x:f'{x:.2f}'
summary=[]
for (q,end),d in s.groupby(['q','end']):
    sizes=d.groupby('pop')['size'].first()
    assert d.groupby('pop')['size'].nunique().max()==1
    row=[q,end,sizes['all'],sizes['refit']]
    for omit,h in d.groupby('omit_coverage'):
        assert len(h)==(8 if omit else 16)
        row.extend([fmt(h.equal_pct.median()),fmt(h.equal_pct.max())])
    summary.append(row)
emit('bandsummary',summary)
pairs=[]
for (q,omit),d in s.groupby(['q','omit_coverage']):
    j=limit[q]
    for rule in ['equal','free']:
        def wide(col):return d.pivot(index=['pop','spec','cv'],columns='end',values=col)
        v=wide(rule+'_joint')
        n=wide('size')
        pct=100*v/n
        diff=v[j]*n[j-1]-v[j-1]*n[j]
        pairs.append([q,'Reduced' if omit else 'Reference',rule.title(),j-1,j,fmt(pct[j-1].median()),fmt(pct[j].median()),sum(diff>0),sum(diff==0),sum(diff<0)])
emit('bandpairs',pairs)
fig,axes=plt.subplots(1,2,figsize=(8.2,3.95))
fig.subplots_adjust(left=.092,right=.995,bottom=.105,top=.78,wspace=.26)
for ax,(pop,d) in zip(axes,figdata.groupby('pop')):
    data=d.pivot(index=['spec','cv'],columns='end',values='equal_pct')
    ax.set(xlim=(0,6),ylim=(8,0))
    ax.axis('off')
    ax.text(3,-1.1,'Full cohort' if pop=='all' else 'Excluding early departures',ha='center',fontsize=11,weight='bold',color='#15354a')
    for j in range(6):ax.text(j+.5,-.23,f'{j}–{j+1}%',ha='center',fontsize=8.7,weight='bold')
    for i,((sp,cv),r) in enumerate(data.iterrows()):
        ax.text(-.09,i+.52,sp+'/'+cv,ha='right',va='center',fontsize=8.8)
        for j,val in enumerate(r):
            bg,fg=('#eff2f4','#465460') if val==0 else (('#c4e7e3','#0c353d') if val<5 else (('#508d8d','white') if val<10 else ('#12495b','white')))
            ax.add_patch(Rectangle((j,i),1,1,facecolor=bg,ec='white',lw=1))
            ax.text(j+.5,i+.5,f'{val:.1f}' if val else '0',ha='center',va='center',color=fg,fontsize=9.1,weight='bold' if val>=5 else 'normal')
fig.text(.5,.955,'Share of newly reserved places omitted by both proposals (%)',ha='center',fontsize=12,weight='bold',color='#15354a')
fig.text(.54,.04,'Rank band in the original list, as a percentage of eligible students',ha='center',fontsize=9)
save_figure(fig,"T1")
clean=figdata[~(figdata.spec.str.startswith('V')&(figdata.cv=='G'))]
w=clean.pivot(index=['pop','spec','cv'],columns='end',values='equal_pct')
assert len(w)==12 and (w[6]>w[5]).sum()==10 and (w[6]==w[5]).sum()==2
w.to_csv(OUTPUT/'band_exclusion.csv')

rank_rates=figdata.pivot(index=['pop','spec','cv'],columns='end',values='equal_pct')
delta=(rank_rates[6]-rank_rates[5]).rename('change_pp')
assert len(delta)==16 and round(delta.median(),2)==4.62
rank_rates[[5,6]].rename(columns={5:'band5_pct',6:'band6_pct'}).join(delta).to_csv(OUTPUT/'paired_rank_changes.csv')

# Ranks through 4% are fixed. The next two bands supply the remaining bookings up to 5%.
detail=[]
overview=[]
for (pop,sp,cv),rows0 in figdata.groupby(['pop','spec','cv']):
    part=rows0.set_index('end')
    row=['Full' if pop=='all' else 'Retained',sp+'/'+cv]
    a,b=int(part.loc[5,'size']),int(part.loc[6,'size'])
    for mode in ['free','equal']:
        col=mode+'_joint'
        base=int(part.loc[1:4,col].sum())
        j5,j6=int(part.loc[5,col]),int(part.loc[6,col])
        before=base+j5
        minimum=base+max(0,j5+j6-b)
        maximum=base+min(a,j5+j6)
        assert minimum<=before<=maximum
        h=100
        assert h<=min(a,b)
        expected=before+h*(j6/b-j5/a)
        assert minimum<=expected<=maximum
        detail.append([pop,sp,cv,mode,a,b,base,j5,j6,before,minimum,maximum,expected])
        row.extend([before,minimum,maximum,f'{expected:.1f}'])
    overview.append(row)
pd.DataFrame(detail,columns=['pop','spec','cv','rule','a','b','base','j5','j6','ranked','minimum','maximum','local_mean_100']).to_csv(OUTPUT/'local_bookings.csv',index=False)
assert len(overview)==16
emit('localoffers',overview)
