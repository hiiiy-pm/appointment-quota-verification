"""Plot changes of measured minima and solve durations on matched inputs."""
from decision_figures import plt, np, OUT, D, navy, blue, amber, grey, save
from performance_controls import read, BASE


def switches():
    d = read(OUT,'method_stability')
    d = d[d.screen=='shift'].copy()
    d['key'] = d.task.map({'near':0,'one':1,'span':2,'1':0,'10':1})
    d = d.sort_values(['n','key'])
    keys = ['Linux','W1','W2','W3','W4','R1','R2','R3']
    fig,ax = plt.subplots(figsize=(7.36,3.55))
    ticks = []
    for i,r in enumerate(d.itertuples()):
        ticks.append(f'{r.n} pools, {r.task}' if r.n<1000 else f'{r.n:,} names, event {r.task}')
        for j,k in enumerate(keys):
            change = getattr(r,k)!=r.Linux
            ax.add_patch(plt.Rectangle((j-.49,i-.47),.98,.94,color='#F7DFCC' if change else '#E6F2F2',lw=0))
            ax.text(j,i,getattr(r,k).title(),ha='center',va='center',
                    color='#872F11' if change else navy,weight='bold' if change else 'normal')
    ax.set(xticks=np.arange(8),xticklabels=keys,xlim=(-.5,7.5),ylim=(len(d)-.5,-.5),
           yticks=np.arange(len(d)),yticklabels=ticks)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=5)
    ax.spines[:].set_visible(False)
    save(fig,'minimum_map')


def deadlines():
    c = read(BASE/'interleaved','experiment').query('p==32')
    fig,axes = plt.subplots(1,2,figsize=(7.42,3.28),sharey=True,sharex=True)
    for i,(name,folder,col,mark) in enumerate([('A','followup',grey,'s'),('B','repeat',blue,'o'),('C',None,amber,'^')]):
        if folder:
            t = read(BASE/folder,'solver_runs').query('limit==12')
            u = read(BASE/folder,'no_budget')
            t = t.assign(wall=t.solve_ms/1000)
            u = u.assign(wall=u.solve_s)
        else:
            t,u = c[c.limit==12],c[c.limit==0]
        for ax,data in zip(axes,[t,u]):
            assert set(data.seed)==set(range(5))
            for status,g in data.groupby('status'):
                ax.scatter(g.wall,g.seed+(i-1)*.26,marker=mark,s=22,
                           edgecolors=col,facecolors='white' if status else col,lw=1.1,zorder=4)
            ax.text(.02+.34*i,1.05,f'{name}   {sum(data.status==0)}/5',color=col,
                    transform=ax.transAxes,weight='bold',fontsize=8.5)
    for ax,title in zip(axes,['12 s setting','No solver limit']):
        ax.set(ylim=(4.55,-.55),yticks=range(5),xlabel='Elapsed call time (s)')
        ax.set_title(title+'   /   optimal returns',loc='left',pad=24)
        for y in [0,2,4]:
            ax.axhspan(y-.48,y+.48,color='#F0F4F7',lw=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlim(left=0)
    axes[0].axvline(12,color=grey,ls='--',lw=.9)
    axes[0].set_ylabel('Input seed')
    for i,(col,mark) in enumerate([(grey,'s'),(blue,'o'),(amber,'^')]):
        axes[1].scatter([],[],color=col,marker=mark,s=22,label='Trial '+'ABC'[i])
    for outcome,fc in [('Limit','white'),('Optimal',navy)]:
        axes[1].scatter([],[],edgecolor=navy,facecolor=fc,s=22,label=outcome)
    fig.legend(loc='lower center',bbox_to_anchor=(.52,-.21),ncol=5,frameon=False)
    fig.subplots_adjust(wspace=.09)
    save(fig,'trial_durations')


if __name__=='__main__':
    switches()
    deadlines()
