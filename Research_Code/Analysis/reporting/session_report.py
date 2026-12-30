import csv,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sessions import cuts
rows=list(csv.DictReader(open('sessions.csv')))
mem=[r for r in rows if r['rep']=='memory']
times=[r for r in rows if r['rep']!='memory']
assert len(times)==1080 and len(mem)==75
def med(n,c,key):
    if key=='mem':
        a=[int(x['peak_bytes'])/1024 for x in mem if x['n']==str(n) and x['method']==c]
        return st.median(a) if a else None
    group=[r for r in times if r['n']==str(n) and r['method']==c]
    return st.median(st.median(float(r[key]) for r in group if r['seed']==str(seed)) for seed in range(20))
methods=['Fill','Scan','Dense','Compact','List','Tree']
colors=['#123955','#3578B1','#7842A3','#007469','#BF4914','#886516']
def figrow():
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none',
                         'text.color':'#163854','axes.labelcolor':'#163854','axes.titlecolor':'#163854'})
    fig,axes=plt.subplots(1,3,figsize=(7.45,3.20),sharey=True)
    fig.subplots_adjust(bottom=.293,top=.797,left=.094,right=.978,wspace=.17)
    for panel,(ax,n) in enumerate(zip(axes,[1000,10000,50000])):
        ax.axvspan(10,25,color='#ECE4CF',lw=0)
        for j,c in enumerate(methods):
            y=[med(n,c,'ms'+str(u)) for u in cuts]
            ax.plot(cuts,y,label=c,marker=['s','o','^','D','x','+'][j],color=colors[j],
                    ms=3.5 if j in (0,3) else 3.6,lw=1.2 if j in (0,3) else 1.0,
                    ls=['-','--',':','-','--','-.'][j],
                    markevery=[(0,2),(1,2),(0,3),(0,1),(1,3),(2,3)][j],
                    mfc='white' if j in (1,2) else colors[j],mew=.9)
        if panel:
            lo,hi,ticks=(1.32,4.7,[2,4]) if panel==1 else (10.0,14.6,[11,14])
            zoom=ax.inset_axes([0,.009,1,.208 if panel==1 else .29])
            zoom.set(xscale='log',xlim=(.7,1450),ylim=(lo,hi),facecolor='#EEF3F6')
            for j in (2,4,5):
                path=ax.lines[j]
                zoom.plot(*path.get_data(),color=colors[j],ls=path.get_linestyle(),
                          marker=path.get_marker(),ms=3.3,lw=1,mew=.85,
                          markevery=(0,2) if j==2 else (1,2) if j==4 else (0,1),
                          mfc=path.get_markerfacecolor())
            zoom.set_yticks(ticks)
            zoom.tick_params(axis='y',labelsize=9.4,length=0,pad=2)
            zoom.set_xticks([])
            zoom.minorticks_off()
            zoom.spines[:].set_visible(False)
            zoom.text(.045,.605,'Detail (ms)',transform=zoom.transAxes,fontsize=9.4)
        ax.set(xscale='log',yscale='log',xlim=(.7,1450),ylim=(.022,800))
        ax.set_title(f'{"ABC"[panel]}   {n:,} candidates',loc='left',pad=24,fontsize=10,weight='bold')
        val=med(n,'Fill','ms1000')/med(n,'Compact','ms1000')
        ax.text(0,1.055,'Fill/Compact at 1,000',transform=ax.transAxes,fontsize=9.4,color=colors[3])
        ax.text(1,1.055,f'{val:.1f}×',ha='right',transform=ax.transAxes,fontsize=9.4,color=colors[3],weight='bold')
        ax.set_xticks([1,10,25,100,1000],['1','10','25','100','1,000'])
        ax.set_yticks([.1,1,10,100],['0.1','1','10','100'])
        ax.tick_params(labelsize=9.4,length=0,pad=4)
        ax.minorticks_off()
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#DCE5EA',lw=.6)
    axes[0].set_ylabel('Cumulative time (ms)',fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False,
               fontsize=9.4,columnspacing=1.45,handlelength=2.1)
    fig.text(.535,.14,'Booking changes processed',fontsize=9.5,ha='center')
    for ext in ('pdf','svg','png'):
        fig.savefig('workloads.'+ext,dpi=240)
    plt.close(fig)
figrow()
with open('session_summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['n','method','validation_ms','setup_ms','event_loop_ms','peak_KiB']+list(cuts))
    for n in [1000,10000,50000]:
        for c in methods:
            vals=[med(n,c,key) for key in ['validation_ms','setup_ms','events_ms','mem']+['ms'+str(t) for t in cuts]]
            v=[round(x,4) if x is not None else '' for x in vals]
            w.writerow([n,c]+v);print(n,c,*v)
from itertools import combinations
from boundary_check import full
from random import Random
k=40
fig,axes=plt.subplots(1,3,figsize=(10,4.3),sharey=True)
palette=['#E1E7EA','#006F77','#C39631','#B34419','#BAAFD6','#523378']
labels=['Infeasible','Expand only','Tie only','Restrict only','Tie and one sign','Both signs']
def category(o,a,k,f,m):
    new=[i+1 for i,x in enumerate(o) if x not in a]
    if not (f<=k-m<=len(a) and m<=len(new)):return 0
    def c(j,hi):
        if j==0:return 0
        if j>len(new):return len(o)+1
        r=new[j-1];above=r-j
        return r+(min(f,len(a)-above) if hi else max(0,f-above))
    if c(m,False)>k:return 1
    if c(m+1,True)<=k:return 3
    exp=c(m,True)>k;rest=c(m+1,False)<=k
    return 5 if exp and rest else 4 if exp or rest else 2
from itertools import product
checks=0
for n in range(1,8):
 for tags in product((0,1),repeat=n):
    o=list(range(n));a={i for i in o if tags[i]}
    for cap in range(1,n+1):
     for f in range(min(len(a),cap)+1):
      for m in range(cap+1):
        z={full(o,a,set(h),cap,m) for h in combinations(a,f)}
        exact=5 if {'expand','restrict'}<=z else 4 if len(z)>1 else ['infeasible','expand','tie','restrict'].index(next(iter(z)))
        if category(o,a,cap,f,m)!=exact:raise AssertionError
        checks+=1
print('map checks',checks)
for ax,name in zip(axes,['Originals first','Interleaved','Shuffled']):
    a=set(range(k));o=list(range(2*k))
    if name=='Interleaved':o=[u for i in range(k) for u in (i,i+k)]
    if name=='Shuffled':Random(455).shuffle(o)
    matrix=[[category(o,a,k,f,m) for f in range(k+1)] for m in range(k+1)]
    edges=[100*(v-.5)/k for v in range(k+2)]
    ax.pcolormesh(edges,edges,matrix,cmap=ListedColormap(palette),vmin=-.5,vmax=5.5,
                  shading='flat',edgecolors='face',linewidth=.16)
    ax.set_aspect('equal')
    ax.set_xticks(range(0,101,25))
    ax.set_yticks(range(0,101,25))
    ax.set_title(name,fontsize=14,weight='bold',pad=9);ax.tick_params(labelsize=12,length=0)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel('Quota / capacity (%)',fontsize=12.5)
fig.subplots_adjust(bottom=.34,top=.885,left=.092,right=.983,wspace=.17)
fig.text(.534,.20,'Bookings / capacity (%)',ha='center',fontsize=12.5)
fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(palette,labels)],loc='lower center',ncol=3,frameon=False,fontsize=12)
fig.savefig('quota_map.pdf')
