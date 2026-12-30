"""Decision intervals, conditional probabilities and paired verification burdens."""

import pandas as pd
from scipy.stats import hypergeom
from decision_figures import plt, np, OUT, navy, blue, amber, grey, save


def read(name):
    return pd.read_csv(OUT / "joint" / (name + ".csv"))


def table(name, rows):
    text = "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    (OUT / ("joint_" + name + ".tex")).write_text(text, encoding="utf8")


def span(x):
    return str(min(x)) if min(x) == max(x) else f"{min(x)}--{max(x)}"


def figure():
    d=read("distance").query('term=="both"')
    b=read("bounds").query('term=="J" and reorder==1 and decimals!=1')
    fig,(ax,right)=plt.subplots(1,2,figsize=(7.2,3.12),gridspec_kw={'width_ratios':[1.12,1]})
    fig.subplots_adjust(wspace=.34)
    for axis,title,sub in [(ax,'A   Can the sign change?','October  /  75% initially booked'),
                           (right,'B   Stability by distance to entry','Both intakes  /  distance in places')]:
        axis.set_title(title,loc='left',fontsize=9.4,pad=24)
        axis.text(0,1.045,sub,transform=axis.transAxes,fontsize=7.8,color=grey)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
    for m,col in [(137,amber),(150,blue)]:
        ax.vlines(m,-.34,3.32,color=col,ls='--',lw=1.15)
        ax.text(m,-.86,f'{m}',ha='center',va='center',color=col,weight='bold')
    for y,r in enumerate(b.itertuples()):
        lo,hi=r.low,r.high
        ax.plot([lo,hi],[y,y],lw=2.1,color=navy,zorder=1)
        ax.scatter([lo,hi],[y,y],s=22,color=navy,marker='|',zorder=3)
        ax.text(lo,y-.285,str(lo),va='center',ha='center',weight='bold',size=7.5,color=navy,
                bbox=dict(facecolor='white',edgecolor='none',pad=.45))
        ax.text(hi+1.3,y,str(hi),va='center',ha='left',weight='bold',size=7.5)
        for m,col in [(137,amber),(150,blue)]:
            inside=lo<m<hi
            ax.scatter(m,y,s=35,marker='D' if inside else 'o',color=col if inside else 'white',
                       edgecolor=col,lw=1,zorder=5)
    ax.set(xlim=(122,188),ylim=(3.78,-1),yticks=range(4),yticklabels=['Full','4 d.p.','3 d.p.','2 d.p.'],
           xticks=[130,140,150,160,170,180],xlabel='Newcomers admitted by rank')
    ax.tick_params(labelsize=7.6)
    for i,r in enumerate(d.itertuples()):
        val=100*r.stable/r.targets
        col=blue if i<5 else navy
        right.barh(i,100,height=.48,color='#E9EFF3')
        right.barh(i,val,height=.48,color=col)
        right.text(105,i,f'{val:.1f}%',ha='left',va='center',weight='bold',color=col,fontsize=7.9)
    right.set(yticks=range(6),yticklabels=['≤'+i if i!='all' else 'All' for i in d.radius],
              xlim=(0,139),xticks=[0,25,50,75,100],xlabel='Stable targets (%)')
    right.invert_yaxis()
    right.tick_params(labelsize=7.6)
    save(fig,'eligibility')


def lotteries():
    data = read("lotteries")
    rows = []
    for (source, year, mode, d), g in data.groupby(
        ["fit", "test", "design", "decimals"], sort=False
    ):
        label = {
            "reference": "Original",
            "positive": "Active",
            "events": "Events",
            "full": "Four",
        }[mode]
        if d >= 0:
            label = f"{d} d.p."
        flips = ((g.shared - g.m) * (g.renewed - g.m) < 0).sum()
        rows.append(
            [
                label,
                source,
                year,
                g.m.iloc[0],
                span(g.tie),
                span(g.overlap),
                span(g.shared),
                span(g.renewed),
                flips,
            ]
        )
    table("draws", rows)
    fig,axes=plt.subplots(3,1,figsize=(7.15,3.51),sharex=True)
    fig.subplots_adjust(left=.26,right=.79,hspace=.39)
    for ax,(rule,d,title) in zip(axes,[('events',-1,'A   Events only'),('full',-1,'B   Four fields'),('full',2,'C   Two decimals')]):
        r=data.query('fit==2021 and design==@rule and decimals==@d and seed==0').iloc[0]
        q=np.arange(r.low,r.high+1)
        mass=hypergeom.pmf(q-r.strict,r.tie,r.outsiders,r['take'])
        assert abs(mass.sum()-1)<1e-9
        peak=max(mass)
        ax.set(xlim=(0,160),ylim=(-.28*peak,1.25*peak))
        ax.axvspan(0,r.m,color='#EFF7F6')
        ax.axvspan(r.m,160,color='#FCF2ED')
        ax.axvline(r.m,ls='--',lw=1.1,color=grey)
        ax.bar(q,mass,width=1.0,color=navy,lw=0)
        ax.hlines(-.13*peak,r.low,r.high,color='#90A8B8',lw=2)
        ax.scatter(r.shared,-.13*peak,s=35,marker='D',color=blue if r.shared<r.m else amber,
                   edgecolor='white',lw=.6,zorder=4)
        ax.text(-.035,.74,title,transform=ax.transAxes,ha='right',size=8.2,weight='bold')
        ax.text(-.035,.30,f'Carried count  {r.shared}',transform=ax.transAxes,ha='right',size=7.7,color=grey)
        ax.text(.025,.7,'Range  '+(str(r.low) if r.low==r.high else f'{r.low}–{r.high}'),
                transform=ax.transAxes,fontsize=7.6,color=navy)
        ax.text(1.04,.69,'Strict reversal',transform=ax.transAxes,fontsize=7.6,color=grey)
        risk='0' if not r.p_flip else '> 0.9999' if r.p_flip>.9999 else f'{r.p_flip/1e-14:.2f}'+r' $\times 10^{-14}$'
        ax.text(1.04,.27,risk,transform=ax.transAxes,fontsize=9,color=navy,weight='bold')
        ax.text(.025,.38,f'Peak mass  {peak:.1%}',transform=ax.transAxes,fontsize=7.6,color=grey)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].text(55,1.14,'Expansion',color=blue,ha='center',transform=axes[0].get_xaxis_transform(),weight='bold')
    axes[0].text(110,1.14,'110',color=navy,ha='center',transform=axes[0].get_xaxis_transform(),weight='bold')
    axes[0].text(138,1.14,'Restriction',color=amber,ha='center',transform=axes[0].get_xaxis_transform(),weight='bold')
    axes[-1].set(xticks=[0,25,50,75,100,125,150],xlabel='Newcomers under the December ranking')
    save(fig,'joint_draws')


def workload():
    mask = read("mask")
    local = mask.query('target_type=="local"')
    rows = []
    p = local.pivot(
        index=["term", "design", "trial"], columns="policy", values="checks"
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.95), sharey=True)
    fig.subplots_adjust(wspace=0.12)
    for ax, (term, title) in zip(axes, [("B", "A   February"), ("J", "B   October")]):
        for i, design in enumerate(["uniform", "holders", "cutoff", "module"]):
            g = p.sort_index().loc[term, design]
            v = local.query('policy=="priority" and design==@design and term==@term')
            gap = g.random - g.priority
            rows.append(
                [
                    term,
                    design,
                    v.hidden_exits.sum(),
                    v.naive_error.sum(),
                    (v.checks == 0).sum(),
                    f"{g.random.mean():.2f}",
                    f"{g.priority.mean():.2f}",
                    (gap > 0).sum(),
                    (gap < 0).sum(),
                ]
            )
            for value in sorted(set(gap)):
                freq=(gap==value).sum()
                ax.scatter(value,i,s=6+4.0*freq,marker='o',edgecolors='white',lw=.35,
                           color=blue if value>0 else amber if value<0 else grey,alpha=.79)
            ax.scatter(gap.mean(),i+.26,marker='^',s=21,color=navy,zorder=4)
            label=f'{gap.mean():+.2f}'.replace('-','−')
            ax.text(61,i,label,va='center',ha='right',weight='bold',fontsize=7.6)
        ax.axvline(0,ls=':',color=grey,lw=1,zorder=0)
        ax.set_title(title,loc='left',fontsize=9.2)
        ax.text(.975,1.05,'Mean',transform=ax.transAxes,ha='right',color=grey,size=7.6)
        ax.set(xlim=(-41,64),xticks=[-40,-20,0,20,40],yticks=range(4),
               yticklabels=['Uniform','Holders','Cutoff','Module'],ylim=(3.54,-.42),
               xlabel='Checks saved by priority')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=7.6)
    save(fig,'joint_work')
    table('work',rows)


if __name__ == "__main__":
    table("enum", read("enumeration").itertuples(index=False, name=None))
    table(
        "bounds",
        [
            [t, "Full" if d == -1 else d, *g.low, *g.high]
            for (t, d), g in read("bounds").groupby(["term", "decimals"], sort=False)
        ],
    )
    table(
        "distance",
        read("distance").query('term=="both"').itertuples(index=False, name=None),
    )
    coverage = read("coverage")
    coverage["field"] = coverage.field.map(
        dict(
            pft_events="Events",
            pft_days_logged="Days logged",
            pft_assignment_submissions="Assignments",
            pft_test_submissions="Tests",
        )
    )
    table("coverage", coverage.itertuples(index=False, name=None))
    figure()
    lotteries()
    workload()
