"""Factorial calendar comparison, transferred scores and solver scaling displays."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42, 'svg.fonttype':'none', 'font.family':'DejaVu Sans'})
from field_report import read,tex,pretty,out
from matplotlib.lines import Line2D

def save(fig,name):
    for ext in ['pdf','svg']:
        fig.savefig(out/(name+'.'+ext))
    plt.close(fig)

def permissions():
    data=read('permissions')
    assert len(data)==28
    full=[]
    for term,name in zip('BJ',['February','October']):
        for u,v in [(0,0),(0,1),(1,0),(1,1)]:
            block=[r for r in data if r['term']==term and int(r['shared_seats'])==u and int(r['cross_module_swaps'])==v]
            first=block[0]
            m=int(first['M'])
            e=int(first['entry'])
            costs={int(x['target']):x['cost'] for x in block}
            assert len(costs)==len(block)==3+(term=='B')
            for r in block:
                assert int(r['entry'])==e and (r['cost']=='inf' or int(r['cost'])==int(r['replayed']))
                if u==v:
                    ref,=[z for z in read('module_targets') if z['term']==term and z['layout']==('pooled' if u else 'separate') and z['target']==r['target']]
                    assert ref['E']==r['entry'] and ref['cost']==r['cost']
            full.append([name,['Local','Shared'][u],['Local','Cross'][v],m,e,*[costs[t] for t in (m+1,m,m-1)],costs.get(100,'--')])
    with (out/'article/Table_6.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['Intake','Places','Exchanges','M','Entry','Cost above','Cost to tie','Cost to reverse','Cost at 100'])
        w.writerows(full)
    tex('article/Table_6',[[pretty(i) for i in row] for row in full])
    tex('mandatory',[list(r.values()) for r in read('saturation')])
    print('Permission checks',len(data),sum(r['cost']!='inf' for r in data),sum(int(r['replayed']) for r in data))

def transferred():
    rows=read('transfer_check')
    assert len(rows)==18
    values=[]
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.75),sharey=True)
    for ax,season,title in zip(axes,'BJ',['A   February','B   October']):
        for j,r in enumerate(x for x in rows if x['term']==season):
            m,e,lo,hi=[int(r[x]) for x in ['M','E','minimum','maximum']]
            assert int(r['lo'])<=m-1<m+1<=int(r['hi']) and lo<=e<=hi
            for q,key in zip([m-1,m,m+1],['down','tie','up']):
                assert (lo<=q<=hi)==(r[key]!='inf')
            values.append([season,*[r[x] for x in 'rate core k held locked M E'.split()],f"{r['lo']}--{r['hi']}",f'{lo}--{hi}',*[pretty(r[x]) for x in ['down','tie','up']]])
            y=8-j
            col=['#147673','#30538a','#ad4b1f'][j%3]
            ax.plot([m-hi,m-lo],[y,y],lw=2.8,color=col,solid_capstyle='round')
            ax.scatter(m-e,y,s=22,c=col,zorder=4,edgecolors='white',linewidths=.5)
            if j in (2,5):ax.axhline(y-.5,color='#d3dae3',lw=.7)
        ax.set_title(title,loc='left',fontsize=10,weight='bold')
        ax.axvline(0,c='#333333',linestyle=':',lw=1)
        ax.set_xlim(-15,20)
        ax.set_ylim(-.6,8.6)
        ax.set_xlabel('Quota minus attainable entry',fontsize=9)
        ax.tick_params(labelsize=8,length=2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(8,-1,-1),[f'{s}%   /   {c}%' for s in [5,10,15] for c in [25,50,75]])
    fig.subplots_adjust(left=.16,right=.97,bottom=.20,top=.87,wspace=.11)
    save(fig,'transfer_range')
    tex('transfer_rows',values)

def scaling():
    d=pd.read_csv('performance/scale.csv')
    cert=pd.read_csv(out/'scale_check.csv')
    assert len(cert)==45
    rows=[]
    for (p,n,method),x in d.groupby(['p','n','method']):
        assert len(x)==5 and np.allclose(x.setup+x.solve+x.path,x.total)
        med=x.median(numeric_only=True)
        good=x[x.cost.notna()]
        def fmt(y):return '--' if pd.isna(y) else f'{y:.2f}'
        rows.append([p,n,method,sum(x.status=='optimal'),len(good),fmt(med.setup),fmt(med.solve),
                     fmt(good.path.median()),fmt(med.total),fmt(med.replay),f'{med.peak:.1f}'])
    tex('solver_rows',rows)
    fig,axes=plt.subplots(1,2,figsize=(7.25,3.32))
    for j,(ax,field,title) in enumerate(zip(axes,['total','peak'],['A   Time through return (ms)','B   Peak working set (MiB)'])):
        for i,((p,n),x) in enumerate(d.groupby(['p','n'])):
            for m,dx,col in [('DP',-.15,'#006761'),('IP',.15,'#ac4a24')]:
                z=x[x.method==m]
                for a,r in enumerate(z.itertuples()):
                    ax.scatter(i+dx+(a-2)*.052,getattr(r,field),s=14,marker='o' if r.status=='optimal' else 'x',c=col,linewidth=.8)
        ax.set_title(title,loc='left',fontsize=10,weight='bold')
        ax.set_xticks(range(9),['100','400','1k']*3,rotation=0)
        ax.axvspan(2.5,5.5,fc='#F0F5F7',zorder=-2)
        for x in [2.5,5.5]:ax.axvline(x,c='#d2dbe1',lw=.8)
        for x,p in zip([1,4,7],[2,8,32]):ax.text(x,-.245,str(p)+' pools',ha='center',fontsize=8,weight='bold',color='#17364C',transform=ax.get_xaxis_transform())
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',lw=.5,color='#d1d9e2')
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    axes[0].set_yscale('log')
    fig.subplots_adjust(left=.08,right=.98,bottom=.35,top=.88,wspace=.25)
    fig.legend([Line2D([],[],c=c,ls='',marker=m,ms=5) for c,m in [('#006761','o'),('#ac4a24','o'),('#ac4a24','x')]],
               ['Dynamic program','Integer optimum','Integer time limit'],loc='lower center',frameon=False,ncol=3,fontsize=8.5)
    save(fig,'scale_profile')
if __name__=='__main__':
    permissions()
    transferred()
    scaling()

