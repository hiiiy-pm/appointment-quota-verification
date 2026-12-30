"""Generate the eligibility, workload and transfer tables and vector figures."""
from pathlib import Path
import pandas as pd
from decision_figures import plt, np, OUT, navy, blue, amber, grey, save


def read(key):
    return pd.read_csv(OUT/'field'/(key+'.csv'))


def show(x):
    if pd.isna(x):
        return 'NA'
    if isinstance(x, str):
        return x
    return str(int(x))


def table(name, rows):
    text = ''.join(' & '.join(map(show,row))+r'\\'+'\n' for row in rows)
    (OUT/('field_'+name+'.tex')).write_text(text,encoding='utf-8')


def displays():
    d = read('directions')
    a = read('annual')
    p = read('policies')
    f = read('forecasts')
    t = read('tie_keys')
    table('bounds',[[x.term,x.pct,x.held,x.entrants,x.lo,x.hi,x.left,x.right,
                     x.robust,x.stable,x.opposed] for x in d.itertuples()])
    table('info',[[x.term,x.pct,x.feasible,x.wrong,x.count_low,x.count_high,x.defer,
                   x.orig_unknown,x.held_unknown,x.selected_unknown] for x in d.itertuples()])
    table('moves',[[x.term,x.pct,x.rule,x.entrants,x.displaced,x.changed,x.exits,x.unknown]
                   for x in p.itertuples() if x.rule!='carry' or x.pct==75])
    table('transfer',[[x.term,x.version,x.train,x.start,x.end,x.k,x.held,x.m,x.entrants,x.shift]
                      for x in read('transfer').itertuples()])
    table('windows',[[x.term,x.day,x.training,x.events,x.peak_day,x.peak_count,x.test,x.observed]
                     for x in read('windows').itertuples()])
    rows = []
    for (term, group, model), y in f.groupby(['term','group','model'],sort=False):
        n = y.n.sum()
        bias = 100*(y.expected.sum()-y.events.sum())/n
        loss = np.average(y.brier,weights=y.n)
        rows.append([term,group,model,n,y.events.sum(),f'{y.expected.sum():.1f}',f'{bias:.2f}',
                     f'{y.absolute.mean():.2f}',f'{loss:.5f}'])
    table('forecasts',rows)
    table('loss',[[x.term,x.comparator,x.students,x.rows]+[f'{y:.6f}' for y in (x.difference,x.low,x.high)]
                  for x in read('paired_loss').itertuples()])
    table('annual',[[x.year,x.pct,x.rule,x.k,x.held,x.exits,x.entrants,x.events,x.off_peak]
                    for x in a.itertuples()])
    rows = []
    for (year,mode),g in t.groupby(['year','mode']):
        rows.append([year,mode,g.feasible.sum(),g.entrants.min(),f'{g.entrants.median():.1f}',
                     g.entrants.max(),sum(g['shift']>0),sum(g['shift']==0),sum(g['shift']<0)])
    table('ties',rows)
    table('enum',read('enumeration').values.tolist())


def workload():
    d = read('forecasts').query('group=="booked"')
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.6),sharey=True)
    for ax,(term,g),title in zip(axes,d.groupby('term'),['February','October']):
        ax.set_title(title,loc='left')
        obs = g[g.model=='mean']
        ax.bar(obs.day,obs.events,color='#D6E2EA',width=11,label='Recorded exits')
        for model,label,col,marker in [('mean','Training mean',grey,'s'),('module','Module',blue,'o'),
                                        ('activity','Activity',amber,'^')]:
            sub = g[g.model==model]
            ax.plot(sub.day,sub.expected,color=col,marker=marker,label=label,lw=1.35,ms=4.3)
        ax.set(xlabel='Forecast day',xticks=obs.day,ylim=(0,89))
        if title=='February':
            x=obs.day.iloc[0]
            for y,col,dy in [(sub.expected.iloc[0],amber,0),(obs.events.iloc[0],navy,-3)]:
                ax.annotate(f'{y:.0f}',(x,y),xytext=(8,dy),textcoords='offset points',color=col,
                            fontweight='bold',bbox={'fc':'white','ec':'none','pad':.35})
        ax.grid(axis='y',alpha=.12)
    axes[0].set_ylabel('Exits in next 21 days')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,-.22),frameon=False)
    save(fig,'exit_windows')


def keys():
    d = read('tie_keys')
    fig, axes = plt.subplots(1,2,figsize=(7.2,2.92),sharey=True)
    for ax,(year,g) in zip(axes,d.groupby('year')):
        pair=g.pivot(index='seed',columns='mode',values='shift')[['shared','renewed']]
        assert len(pair)==100 and not pair.isna().any().any()
        count=((pair.shared>0)&(pair.renewed<0)).sum()
        ax.set_title(f'{year}    /    {count} of {len(pair)} reverse',loc='left',fontsize=9.2)
        ax.axhline(0,lw=.9,ls='--',color=grey)
        ax.plot([0,1],pair.to_numpy().T,color='#426686',alpha=.16,lw=.72)
        for i,col in enumerate([blue,amber]):
            q=pair.iloc[:,i]
            ax.scatter([i]*len(q),q,s=8,color=col,zorder=3)
            label=f'{q.min():+d} to {q.max():+d}'.replace('-','−')
            ax.text(.12 if not i else .88,q.median(),label,ha='left' if not i else 'right',
                    va='center',fontsize=8.2,color=col,weight='bold')
        ax.set(xlim=(-.18,1.18),ylim=(-101,300),yticks=[-75,0,75,150,225,300],
               xticks=[0,1],xticklabels=['Carried','Fresh'])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel('Quota minus ranked entrants')
    save(fig,'tie_keys')


if __name__ == '__main__':
    displays()
    workload()
    keys()

