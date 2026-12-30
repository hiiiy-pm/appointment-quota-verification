"""Strict reversal probabilities and conditional distances at nearby quotas."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

D=Path(__file__).resolve().parent
def read(name):
    with (D/name).open(encoding='utf-8-sig') as source:
        return list(csv.DictReader(source))
pmf=read('swap_distribution.csv')
sweep=read('output/target_sweep.csv')
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans',
                     'axes.titlecolor':'#17364C','text.color':'#17364C','axes.labelcolor':'#17364C'})
fig,axes=plt.subplots(2,2,figsize=(7.35,5.6))
for j,(term,label) in enumerate([('B','February'),('J','October')]):
    top,bottom=axes[:,j]
    series=[r for r in sweep if r['intake']==term and r['rule']=='uniform' and -10<=int(r['change'])<=4]
    original=int(next(r['M'] for r in series if r['change']=='0'))
    pivot=min(int(r['M']) for r in series if int(r['expand_median'])>int(r['restrict_median']))
    top.axvline(5,color='#677E8F',ls=':',lw=1,zorder=0)
    bottom.axvspan(pivot-1,pivot,color='#e1e8ee',zorder=0)
    bottom.axvline(original,color='#5c7384',lw=1,ls=':',zorder=1)
    for sign,ink,style,legend,marker in [('expand','#006970','-','Expansion to restriction','o'),
                                         ('restrict','#a53e19','--','Restriction to expansion','s')]:
        group=[r for r in pmf if r['term']==term and r['sign']==sign]
        den=sum(int(r['mass']) for r in group)
        x=list(range(16))
        y=[sum(int(r['mass']) for r in group if int(r['opposite_swaps'])<=i)/den for i in x]
        top.step(x,y,where='post',color=ink,ls=style,lw=1.65,label=legend)
        top.scatter(5,y[5],marker=marker,color=ink,s=21,zorder=4)
        top.annotate(f'{y[5]:.2%}',(5,y[5]),xytext=(7,-13),textcoords='offset points',fontsize=8.3,color=ink,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.55))
        xx=[int(r['M']) for r in series]
        yy=[int(r[sign+'_median']) for r in series]
        bottom.plot(xx,yy,lw=1.45,marker=marker,ms=3.8,ls=style,color=ink)
        bottom.scatter(original,yy[10],s=42,color=ink,edgecolor='white',linewidth=.7,zorder=5,marker=marker)
        bottom.annotate(str(yy[10]),(original,yy[10]),xytext=((-11,7) if sign=='expand' else (5,-12)),textcoords='offset points',
                        fontsize=8.5,color=ink,fontweight='bold')
    top.set(xlim=(0,15),ylim=(-.02,1.045),xticks=[0,3,5,8,10,12,15],yticks=[0,.25,.5,.75,1])
    top.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    top.set_xlabel('Swap budget',fontsize=9)
    top.set_title('AB'[j]+'   '+label+'   ($M='+str(original)+'$)',fontsize=10,loc='left',fontweight='bold')
    bottom.set_xlabel('Exact newcomer quota',fontsize=9)
    bottom.set_title('CD'[j]+'   '+label+' by quota',fontsize=10,loc='left',fontweight='bold')
    bottom.set(xlim=(xx[0]-.4,xx[-1]+.4),ylim=(0,18),yticks=[0,3,6,9,12,15,18],
               xticks=range(xx[0],xx[-1]+1,2))
    assert max(int(row[z+'_median']) for row in series for z in ('expand','restrict'))<=18
    for ax in top,bottom:
        ax.grid(axis='y',linewidth=.55,color='#dce3e8')
        ax.spines[['right','top']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#84909a')
        ax.tick_params(labelsize=8.1)
axes[0,0].set_ylabel('Reversible registers (%)',fontsize=9)
axes[1,0].set_ylabel('Median swaps needed',fontsize=9)
fig.subplots_adjust(left=.105,right=.975,bottom=.155,top=.94,wspace=.24,hspace=.61)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=9)
for ext in ['pdf','png','svg']:
    fig.savefig(D/('Figure_4.'+ext),dpi=360,metadata={'CreationDate':None} if ext=='pdf' else None)
plt.close(fig)

