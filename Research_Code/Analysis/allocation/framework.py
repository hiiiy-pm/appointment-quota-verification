"""Six-seat allocation example for Figure 1."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
root=Path(__file__).resolve().parent
dest=root/'output'/'article'
dest.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'advising'})

fig=plt.figure(figsize=(7.25,3.65))
ax=fig.add_axes([0,0,1,1],xlim=(0,725),ylim=(365,0))
ax.axis('off')
navy='#17364C';teal='#00726B';pale='#E2F2EF';rust='#AD431B';grey='#506678'
def label(x,y,s,size=8.4,color=navy,b=False,ha='left'):
    ax.text(x,y,s,fontsize=size,color=color,va='center',ha=ha,weight='bold' if b else 'normal')
def seat(x,y,person,holder=False,mark=None):
    fc=navy if holder else pale if person in out else '#EFF3F6'
    color='white' if holder else teal if person in out else navy
    ax.add_patch(FancyBboxPatch((x,y-16),28,32,boxstyle='round,pad=0,rounding_size=3',
                 fc=fc,ec=mark or 'none',lw=1.4))
    label(x+14,y,person,9.2,color,True,'center')
    if person in out:
        ax.plot([x+7,x+21],[y+11]*2,lw=1,color=teal)
order='ABCXYZDEF';orig=set('ABCDEF');out=set('XYZ')
label(5,16,'Revised priority',9,navy,True)
label(176,16,'A    B    C    X    Y    Z    D    E    F',9,navy,True)
label(715,16,'6 places   /   2 bookings   /   target 2',8.4,navy,False,'right')
for x,txt in [(5,'Booked'),(104,'Fill by rank'),(345,'Exact quota'),(590,'Net effect')]:
    label(x,64,txt,8.9,navy,True)
for j,pair in enumerate(['AB','AE','EF']):
    y=109+j*80
    held=set(pair)
    remain=[p for p in order if p not in held]
    base=held|set(remain[:4])
    exact=held|set([p for p in remain if p in orig][:2])|set([p for p in remain if p in out][:2])
    removed=base-exact
    added=exact-base
    assert (added,removed)==[({'D'},{'Z'}),(set(),set()),({'Y'},{'C'})][j]
    for i,p in enumerate(pair):
        seat(6+i*34,y,p,True)
    for x,roster,changes,mark in [(104,base,removed,rust),(345,exact,added,teal)]:
        for i,p in enumerate([v for v in order if v in roster]):
            seat(x+32*i,y,p,p in held,mark if p in changes else None)
        label(x,y+30,f'{len(roster&out)} newcomer'+('s' if len(roster&out)>1 else ''),7.8,grey)
    ax.annotate('',(334,y),(302,y),arrowprops=dict(arrowstyle='->',lw=1,color=grey))
    delta=len(exact&out)-len(base&out)
    txt={-1:'−1  Restrict',0:'0  Unchanged',1:'+1  Expand'}[delta]
    label(588,y-7,txt,9,[rust,navy,teal][j],True)
    label(588,y+14,next(iter(added))+' replaces '+next(iter(removed)) if added else 'Same six people',8,grey)
for y in (39,79,155,236,315):
    ax.plot([4,720],[y,y],lw=.65,color='#CEDDE4')
label(5,341,'A–F   Original members',8,navy,True)
label(227,341,'X–Z   Newcomers',8,teal,True)
label(411,341,'Outlines show who leaves and who enters',8,grey)
for ext in ('pdf','svg','tif','png'):
 kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}
 fig.savefig(dest/('Figure_5.'+ext),dpi=600 if ext=='tif' else 300,**kw)
