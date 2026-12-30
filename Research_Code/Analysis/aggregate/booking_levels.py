"""Exploratory comparison of entrant counts, within a fixed ranking and booking level."""
from pathlib import Path
from plots import save_figure
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1]
out=root/'output'
g=pd.read_csv(root/'validation/observed/grid.csv')
key=['pop','spec','cv','omit_coverage','q']
assert len(g)==936 and not g.duplicated(key+['f']).any()
assert (g.groupby(key).M.nunique()==1).all()
assert ((g.margin<0)==g.equal_W_changes.isna()).all()
summary=[]
for tag in ['LW','W']:
    v=g['free_'+tag+'_changes']
    assert not (g.sort_values('f').groupby(key)['free_'+tag+'_changes'].diff()>0).any()
    g[tag+'_shift']=(g.M-v).where(g.margin>=0)
    assert (g.loc[g.margin>=0,'equal_'+tag+'_changes']==g.loc[g.margin>=0,'M']).all()
    for (q,omit),d in g.groupby(['q','omit_coverage']):
        z=d.groupby(key)[tag+'_shift'].agg(['min','max'])
        summary.append([q,omit,tag,len(z),int(((z['min']<0)&(z['max']>0)).sum())])
pd.DataFrame(summary,columns=['capacity','omit','list','settings','reversals']).to_csv(out/'capacity_reversals.csv',index=False)
r=g[(g.q==10)&~g.omit_coverage].copy()
r[key+['f','k','offers','M','margin','free_W_changes','free_LW_changes','W_shift','LW_shift']].to_csv(out/'Figure_3.csv',index=False)
rows=[]
for (pop,spec,cv),d in r.groupby(['pop','spec','cv']):
    d=d.set_index('f')
    a,b=d.loc[5],d.loc[7]
    lo=int(b.free_W_changes+1)
    hi=int(min(a.free_W_changes-1,b.k-b.offers))
    first=d.index[d.W_shift>0]
    x=int(first.min()) if len(first) else None
    assert (x is None or d.loc[x,'margin']>0)
    feasible=[m for m in range(b.k-b.offers+1) if b.free_W_changes<m<a.free_W_changes]
    assert feasible==list(range(lo,hi+1))
    rows.append(['Full' if pop=='all' else 'Retained',spec+'/'+cv,a.M,a.free_W_changes,b.free_W_changes,b.k-b.offers,lo,hi,x or 'None'])
pd.DataFrame(rows,columns=['Cohort','Design','M','New 5','New 7','Open 7','Low','High','First positive']).to_csv(out/'tables/Table_X1.csv',index=False)
(out/'rows/x1.tex').write_text(''.join(' & '.join(map(str,row))+chr(92)*2+chr(10) for row in rows))
assert sum(row[-1]!='None' for row in rows)==12
assert max(row[6] for row in rows)>min(row[7] for row in rows)
p=r.query("pop=='all' and spec=='T10' and cv=='S'").set_index('f')
assert p.loc[[5,6,7,8],'W_shift'].tolist()==[-54,-20,27,116]
navy='#17344A'; orange='#AB461F'; green='#006860';grey='#E0E6E9'
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy})

from matplotlib.patches import Patch
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.25,3.35))
fig.subplots_adjust(left=.066,right=.983,top=.795,bottom=.245,wspace=.32)
for chart,title,subtitle in [(ax,'A   Where the direction changes','Full T10/S  ·  target 405'),
                             (bx,'B   Direction across settings','16 settings per booking level')]:
    chart.set_title(title,fontsize=9.4,loc='left',pad=22,color=navy,weight='bold')
    chart.text(0,1.045,subtitle,fontsize=8,transform=chart.transAxes,color='#506479')
    chart.spines[:].set_visible(False)
    chart.tick_params(length=0,pad=3)
    chart.set_xlabel('Bookings (% of cohort)',labelpad=6)
ax.set(xlim=(3.48,8.53),ylim=(-117,162),xticks=range(4,9),yticks=[-100,-50,0,50,100,150])
ax.set_yticklabels(['−100','−50','0','+50','+100','+150'])
ax.set_axisbelow(True)
ax.grid(axis='y',color=grey,lw=.55)
ax.axhline(0,color=navy,lw=1)
ax.axvline(6.5,ls='--',color='#647882',lw=.9)
for i in range(4,9):
    y=int(p.loc[i,'W_shift'])
    c=green if y>0 else orange
    ax.bar(i,y,width=.65,color=c)
    ax.text(i,y+(6 if y>0 else -6),f'{y:+d}'.replace('-','−'),color=c,weight='bold',
            va='bottom' if y>0 else 'top',ha='center',fontsize=8.3)
ax.text(3.55,119,'Quota minus\nranked entrants',color=navy,fontsize=8,va='top')
bx.set(xlim=(4.47,9.53),ylim=(0,16),xticks=range(5,10),yticks=[0,4,8,12,16])
for i in range(5,10):
    x=r[r.f==i].W_shift
    y=0
    for count,c in [(int((x<0).sum()),orange),(int((x>0).sum()),green),(int(x.isna().sum()),grey)]:
        if count:
            bx.bar(i,count,bottom=y,width=.72,color=c,edgecolor='white',lw=.7,hatch='///' if c==grey else None)
            bx.text(i,y+count/2,str(count),ha='center',va='center',color=navy if c==grey else 'white',weight='bold',
                    bbox=dict(facecolor=grey,pad=.4,edgecolor='none') if c==grey else None)
            y+=count
    assert y==16
fig.legend([Patch(facecolor=c,hatch='///' if c==grey else None,edgecolor='white') for c in [orange,green,grey]],
           ['Restriction (−)','Expansion (+)','Infeasible'],loc='lower center',frameon=False,ncol=3,fontsize=8)
save_figure(fig,'3')
plt.close(fig)
