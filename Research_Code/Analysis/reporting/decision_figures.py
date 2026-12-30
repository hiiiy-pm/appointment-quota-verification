"""Vector plots for paired runtime experiments and fixed-register scenarios."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

D = Path(__file__).resolve().parent
OUT = D/'output'
navy, blue, amber, grey = '#192F48','#006F77','#B34419','#58697A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.titlesize':9,
                     'axes.titleweight':'bold','axes.titlepad':9,'axes.edgecolor':'#B1BBBF',
                     'axes.spines.top':False,'axes.spines.right':False,'text.color':navy,
                     'axes.labelcolor':navy,'axes.titlecolor':navy,'xtick.color':navy,
                     'ytick.color':navy,'pdf.fonttype':42,'svg.fonttype':'none',
                     'svg.hashsalt':'appointments'})


def save(fig,key):
    fig.savefig(OUT/(key+'.pdf'),bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    fig.savefig(OUT/(key+'.svg'),bbox_inches='tight',pad_inches=.05,metadata={'Date':None})
    plt.close(fig)


def measurements():
    data = pd.read_csv(OUT/'order_effects.csv')
    budget = pd.read_csv(OUT/'limit_profile.csv')
    fig,(a,b) = plt.subplots(1,2,figsize=(7.5,2.82),gridspec_kw={'wspace':.50,'width_ratios':[1.15,1]})
    a.axvline(0,color=grey,lw=.8,ls='--')
    for k,(mid,lo,hi,label,color,marker) in enumerate([
            ('gap','low','high','Repeat',grey,'o'),('balanced','lower','upper','Balanced',blue,'s')]):
        y = np.arange(3)+(k-.5)*.29
        a.hlines(y,data[lo],data[hi],color=color,lw=1.6)
        a.scatter(data[mid],y,s=24,marker=marker,color=color,label=label)
    a.set(yticks=[0,1,2],yticklabels=['4 / Near','4 / One','32 / One'],ylim=(2.55,-.55),
          xlim=(-11,8),xticks=[-10,-5,0,5],xlabel='Comparator minus Batch (µs)')
    a.set_title('A   Total time by task',loc='left')
    a.legend(loc='upper left',bbox_to_anchor=(0,-.26),ncol=2,frameon=False,handletextpad=.2,columnspacing=1)
    b.set_title('B   Solver time on five inputs',loc='left')
    for y,(label,sec) in enumerate([('Original',5),('Control',2),('Repeat',5),('Control',8)]):
        g = budget[(budget.series==label)&(budget.seconds==sec)].sort_values('seed')
        b.vlines(sec,y-.36,y+.36,lw=1.2,color=grey)
        for z,item in enumerate(g.itertuples()):
            proved = item.status=='optimal'
            b.scatter(item.elapsed/1000,y+(z-2)*.116,s=20,c=blue if proved else amber,marker='o' if proved else 'x')
    b.set(yticks=range(4),yticklabels=['Original 5 s','Control 2 s','Repeat 5 s','Control 8 s'],
          xlabel='Elapsed solver time (s)',xticks=range(0,9,2),xlim=(0,8.45),ylim=(3.52,-.52))
    b.legend(handles=[Line2D([],[],ls='',color=c,marker=m,markersize=5,label=l) for l,c,m in
              [('Proved',blue,'o'),('Limit',amber,'x')]],frameon=False,ncol=2,handletextpad=.2,
              loc='upper left',bbox_to_anchor=(-.07,-.26),columnspacing=.6)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#E2E9ED',lw=.6)
        ax.tick_params(length=2)
    save(fig,'paired_runtime')


def calendars():
    file = OUT/'ranks/calendar_grid.csv'
    data = pd.read_csv(file if file.exists() else D/'evidence/calendar_grid.csv')
    x = data.query('core==50 and share==20 and transfer==0')
    fig,axes = plt.subplots(1,2,figsize=(7.5,2.96),gridspec_kw={'wspace':.32})
    for ax,term,title in zip(axes,'BJ',['A   February','B   October']):
        g = x[x.term==term].sort_values('blend')
        j = np.arange(len(g))
        m = g.target.iloc[0]
        ax.axhline(m,color=amber,ls='--',lw=1.2)
        ax.vlines(j,g.reachable_min,g.reachable_max,color='#63A7AA',lw=4.7)
        for v in [g.reachable_min,g.reachable_max]:
            ax.hlines(v,j-.1,j+.1,color=blue,lw=1)
        ax.scatter(j,g.E,c=navy,marker='o',s=21,zorder=4)
        ax.set(xticks=j,xticklabels=g.blend,xlabel='Weight on day 41 rank (%)',xlim=(-.42,4.47),
               ylim=(0,110 if term=='B' else 216))
        ax.set_title(title+'   /   target '+str(m),loc='left')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E2E9ED',lw=.6)
        ax.tick_params(length=2)
    axes[0].set_ylabel('Newcomers admitted by rank')
    fig.legend(handles=[Line2D([],[],color=blue,lw=3,label='Reachable interval'),
                Line2D([],[],marker='o',markersize=5,color=navy,ls='',label='Initial entry'),
                Line2D([],[],color=amber,ls='--',label='Exact target')],
                loc='lower center',bbox_to_anchor=(.51,-.19),frameon=False,ncol=3)
    save(fig,'calendar_ranges')


if __name__=='__main__':
    measurements()
    calendars()

