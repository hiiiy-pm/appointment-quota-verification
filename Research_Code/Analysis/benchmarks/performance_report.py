"""Rebuild timing contrasts from raw replicate records, including fresh trials if supplied."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42, 'svg.fonttype':'none', 'font.family':'DejaVu Sans'})
from matplotlib.lines import Line2D

D=Path(__file__).resolve().parent
P=D/'performance'
OUT=D/'output'
def read(path):
    return pd.read_csv(path,float_precision='round_trip')

def export(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)

def bootstrap(x):
    # One bootstrap index per simulated input, shared across methods.
    j=np.random.default_rng(891715).integers(0,len(x),size=(20000,len(x)))
    return np.median(x[j],axis=1)

def compare(source,question,metric,df,first,second):
    a=df[df.method.isin([first,second])].groupby(['seed','method'])[metric].median().unstack()
    assert not a.isna().any().any()
    x,y=a[first].values,a[second].values
    gap=np.median(y)-np.median(x)
    lo,hi=np.percentile(bootstrap(y)-bootstrap(x),[2.5,97.5])
    return dict(run=source,case=question,section=metric,A=first,B=second,n=len(x),
                A_ms=np.median(x),B_ms=np.median(y),difference_us=1000*gap,
                low_us=1000*lo,high_us=1000*hi,A_lower=int(sum(x<y)),B_lower=int(sum(y<x)),
                paired_us=1000*np.median(y-x))

def ranking(label,name,n,load,df,metric):
    med=df.groupby(['seed','method'])[metric].median().unstack().median().sort_values()
    return dict(run=label,task=name,n=n,workload=load,minimum=med.index[0],
                minimum_ms=med.iloc[0],next=med.index[1],next_ms=med.iloc[1])

def standard(label,folder,summary,contrasts):
    s=read(folder/'sessions.csv')
    b=read(folder/'batch_timings.csv')
    assert len(s)==1155 and len(b)==810
    ids=(s[['n','seed','rep','method']],b[b.columns[:-2]])
    s=s[s.rep!='memory'].copy()
    assert (s.groupby(['n','seed','method']).size()==3).all()
    s['common']=s.validation_ms+s.setup_ms
    s['event']=s.ms1-s.common
    b['solve']=b.total_ms-b.setup_ms
    for n,x in s.groupby('n'):
        for load in [1,10,25,50,100,250,500,1000]:
            summary.append(ranking(label,'single',n,str(load),x,'ms'+str(load)))
    for (n,load),x in b.groupby(['p','mode']):
        summary.append(ranking(label,'pools',n,load,x,'total_ms'))
    for case,df,methods,common,work,metrics in [
        ('first',s[s.n==50000],['Fill','Scan'],'common','event',['ms1','validation_ms','setup_ms','event']),
        ('single',b[(b.p==32)&(b['mode']=='one')],['repeat','batch'],'setup_ms','solve',['total_ms','setup_ms','solve'])]:
        pair=df[df.method.isin(methods)].copy()
        pair['equalized']=pair.groupby(['seed','rep'])[common].transform('mean')+pair[work]
        for metric in metrics+['equalized']:
            row=compare(label,case,metric,pair,*methods)
            row['setup_share_pct']=100*(pair[common]/pair[metrics[0]]).median()
            contrasts.append(row)
    for load in ('near','span'):
        x=b[(b.p==32)&(b['mode']==load)]
        for competitor in ('full','repeat'):
            contrasts.append(compare(label,load,'total_ms',x,'batch',competitor))
    if (folder/'first_event.csv').is_file():
        for case,f,methods,cols in [
             ('first','first_event',['Fill','Scan'],['total','validation','setup','event','prepared_query']),
             ('single','one_target',['repeat','batch'],['total','setup','solve','shared_index'])]:
            q=read(folder/(f+'.csv'))
            assert (q.groupby(['seed','position','method']).size()==10).all()
            for c in cols:
                contrasts.append(compare(label+'_paired',case,c,q,*methods))
    return ids

def write_rows(name,rows):
    (OUT/(name+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in rows)+('' if name.startswith('article/') else r'\bottomrule'+'\n'),encoding='utf8')

def run(extra=None):
    global OUT
    folders=dict(Linux=D,W1=P/'windows_1',W2=P/'windows_2',W3=P/'windows_3',W4=P/'windows_4')
    perf=P
    if extra:
        folders['Local']=Path(extra)
        OUT=Path(extra)/'summary'
        perf=Path(extra)/'stress_trials'
    OUT.mkdir(parents=True,exist_ok=True)
    summary=[];pairs=[]
    earlier=None
    for name,folder in folders.items():
        ids=standard(name,folder,summary,pairs)
        if earlier:
            assert all(a.equals(b) for a,b in zip(earlier,ids))
        earlier=ids
    ranks=pd.DataFrame(summary)
    assert len(ranks)==33*len(folders)
    export('performance_order',ranks)
    all_methods=ranks.pivot(index=['task','n','workload'],columns='run',values='minimum')[list(folders)]
    print('Different minima',all_methods.nunique(axis=1).gt(1).sum(),
          'by run',all_methods.ne(all_methods.Linux,axis=0).sum().to_dict())
    paired=pd.DataFrame(pairs)
    export('paired_contrasts',paired)
    trial=read(perf/'streams.csv')
    routes=read(perf/'routes.csv')
    assert len(trial)==1512 and len(routes)==180
    assert (trial.groupby(['percent','mode','method','seed']).size()==3).all()
    assert (routes.groupby(['p','seed','workload']).size()==3).all()
    idx=['percent','mode','method']
    times=trial.groupby(idx+['seed']).median(numeric_only=True).groupby(idx).median().drop(columns='rep')
    export('stream_summary',times.reset_index())
    path=routes.groupby(['p','workload','seed']).median(numeric_only=True).groupby(['p','workload']).median()
    export('route_summary',path.reset_index().drop(columns=['rep','initial','target']))
    comparisons=[]
    for (h,mode),t in trial.groupby(['percent','mode']):
        for a,b in [('Fill','Compact'),('Fill','Scan'),('Tree','Compact'),('Scan','Tree')]+([('Dual','Compact'),('Dual','Tree')] if mode=='variable' else []):
            for metric in ['ms10','ms100']:
                comparisons.append(compare(str(h),mode,metric,t,a,b))
    export('stream_contrasts',comparisons)
    if extra:return
    lines=[]
    for case in ['first','single']:
        subset=paired[(paired['case']==case)&paired.section.isin(['ms1','total_ms','total'])]
        for r in subset.itertuples():
            label=r.run.replace('_paired',' (balanced)')
            lines.append(['First' if case=='first' else 'One',label,f'{r.A_ms:.4f}',f'{r.B_ms:.4f}',
                f'{r.difference_us:+.2f}',f'[{r.low_us:.1f}, {r.high_us:.1f}]',f'{r.A_lower}/{r.n}'])
    write_rows('timing_rows',lines)
    lines=[]
    for (frac,mode,method),r in times.iterrows():
        if method=='Compact' or method=='Dual':
            lines.append([str(frac),mode,method,f'{r.rebuilds:g}',*[f'{r[x]:.3f}' for x in
                         ['checks','setup','rebuild','update','query','ms10','ms100']]])
    write_rows('cost_rows',lines)
    write_rows('path_rows',[[p,n,f'{s.moves:g}',*[f'{s[col]:.3f}' for col in
               ['index_ms','value_ms','plan_ms','replay_ms','total_ms']]] for (p,n),s in path.iterrows()])
    fig,ax=plt.subplots(1,2,figsize=(7.25,3.34),sharex=True,sharey=True)
    colors=['#253755','#ad421f','#007163','#746090','#a76f00']
    symbols=['o','s','D','^','X']
    modes=['near','far','variable','random','reorder']
    for axis,pct,letter in zip(ax,[20,80],'AB'):
        for j,(method,c,symbol) in enumerate(zip(['Fill','Scan','Compact','Tree','Dual'],colors,symbols)):
            for y,mode in enumerate(modes):
                if (pct,mode,method) not in times.index:continue
                x=times.loc[(pct,mode,method),'ms100']
                axis.scatter(x,y+(j-2)*0.149,color=c,s=24,marker=symbol,zorder=3)
        axis.set_xscale('log')
        axis.set(xlim=(.21,40),ylim=(4.6,-.65),yticks=range(5),yticklabels=['Fixed, near','Fixed, far','Alternating','Random','Reranked'])
        axis.set_xticks([.3,1,3,10,30],labels=['0.3','1','3','10','30'])
        axis.set_title(letter+'   '+str(pct)+'% initially booked',fontsize=10,loc='left',fontweight='bold')
        axis.tick_params(axis='both',labelsize=8,length=0,pad=5)
        axis.minorticks_off()
        axis.grid(axis='x',color='#d7dfe3',lw=.55)
        for v in (.5,1.5,2.5,3.5):axis.axhline(v,c='#e5ebed',lw=.6,zorder=0)
        axis.spines[:].set_visible(False)
    fig.subplots_adjust(top=.86,bottom=.285,left=.17,right=.985,wspace=.10)
    fig.text(.57,.137,'Cumulative time through 100 changes (ms, logarithmic scale)',ha='center',fontsize=8.7)
    fig.legend(handles=[Line2D([],[],marker=m,linestyle='',color=c,label=n,markersize=5.5) for m,c,n in
               zip(symbols,colors,['Fill','Scan','Compact','Tree','Dual'])],loc='lower center',ncol=5,frameon=False,fontsize=8.6)
    for ext in ['pdf','svg']:
        fig.savefig(OUT/('variable_requests.'+ext))
    plt.close(fig)

if __name__=='__main__':
    run(sys.argv[1] if len(sys.argv)>1 else None)

