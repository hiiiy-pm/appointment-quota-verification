"""Visualise the order intervention and the return times of matched integer solves."""
from decision_figures import OUT, D, navy, blue, amber, grey, plt, save
from performance_controls import read
import numpy as np


def ordering():
    data = read(OUT,'balanced_order')
    d = data[data.block=='all']
    labels = [f'{r.n} pools / {r.task}' if r.n<10000 else '10,000 / first' for r in d.itertuples()]
    y = np.arange(len(d))
    fig, (a,b) = plt.subplots(1,2,figsize=(7.5,2.92),gridspec_kw={'wspace':.2})
    for ax in [a,b]:
        ax.axvline(0,ls='--',lw=.8,color=grey)
        ax.set(yticks=y,yticklabels=labels if ax==a else [],ylim=(4.55,-.55),
               xlabel='B minus A (µs)')
        ax.tick_params(axis='y',length=0)
        ax.grid(axis='y',lw=.5,color='#E1E6EA')
        ax.set_axisbelow(True)
    a.set_title('A   Both orders pooled',loc='left')
    a.hlines(y,d.low,d.high,color=blue,lw=1.8)
    a.scatter(d.gap,y,color=blue,s=24,zorder=3)
    a.set(xlim=(-72,72),xticks=[-60,-30,0,30,60])
    b.set_title('B   Conditional on order',loc='left')
    b.hlines(y,d.firstA,d.firstB,color='#9AA9B5',lw=1.3)
    b.scatter(d.firstA,y,color=navy,marker='s',s=24,label='A first',zorder=3)
    b.scatter(d.firstB,y,color=amber,marker='o',s=26,label='B first',zorder=3)
    b.set(xlim=(-55,100),xticks=[-50,-25,0,25,50,75,100])
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=2,frameon=False)
    save(fig,'order_by_task')


def return_times():
    trials = read(OUT,'solver_series').query('p==32 and n==400')
    unbounded = read(D/'performance/followup','no_budget').sort_values('seed')
    fig,(a,b) = plt.subplots(1,2,figsize=(7.55,3.0),gridspec_kw={'wspace':.28,'width_ratios':[1.28,1]})
    a.axvline(5,linewidth=1,linestyle='--',color=grey)
    for series,offset,color in [('R1',-.14,grey),('R2',.14,blue)]:
        r = trials[trials.series==series].sort_values('seed')
        for status,marker in [('limit','x'),('optimal','o')]:
            g = r[r.status==status]
            if not len(g):
                continue
            a.scatter(g.solve/1000,g.seed+offset,color=color,marker=marker,
                      s=25,label=series+(' limit' if marker=='x' else ' optimal'),zorder=3)
    a.set_title('A   Five-second setting',loc='left')
    a.set(xlim=(4.45,5.23),xticks=[4.5,4.7,4.9,5.0,5.1,5.2])
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=3,frameon=False,
             handletextpad=.15,columnspacing=.55,fontsize=7.7)
    b.set_title('B   No solver limit',loc='left')
    b.hlines(unbounded.seed,0,unbounded.solve_s,color=blue,linewidth=2)
    b.scatter(unbounded.solve_s,unbounded.seed,color=blue,s=24)
    for row in unbounded.itertuples():
        b.text(row.solve_s+.9,row.seed,str(row.cost),va='center',fontsize=8,color=navy)
    b.set(xlim=(0,30),xticks=[0,5,10,15,20,25,30])
    for ax in (a,b):
        ax.set(yticks=np.arange(5),ylim=(4.55,-.55),xlabel='Elapsed call time (s)',ylabel='Seed')
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.55,color='#DDE3E7')
        ax.tick_params(axis='y',length=0)
    save(fig,'status_times')


if __name__=='__main__':
    ordering()
    return_times()
