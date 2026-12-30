"""Supplementary Figure L.1. List membership and bookings before protection."""
from inputs import OUTPUT
from plots import save_figure
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
x=pd.read_csv(OUTPUT/'leader_and_offers.csv')
s=x.query("pop=='all' and spec=='T10' and cv=='S' and rule=='Free' and seed==0").iloc[0]
n,h,f=map(int,[s.first_union,s.first_joint,s['first']])
assert (n,h,f)==(30,9,1014)
v=pd.read_csv(OUTPUT/'Figure_1.csv')
z=pd.read_csv(OUTPUT/'linked_checks.csv').query("pop=='all' and spec=='T10' and cv=='S' and rule=='as_ranked'").iloc[0]
book=np.array([f-n,z.first_W-h,z.first_LW-h,h],dtype=int)
assert sum(book)==f and (book>=0).all() and (book<=v.students[:4]).all()
pd.DataFrame({'proposals':v.proposals[:4],'bookings':book}).to_csv(OUTPUT/'Figure_1_bookings.csv',index=False)

from matplotlib.path import Path
from matplotlib.patches import PathPatch
navy,teal,rust,grey='#17364C','#00726B','#AB421B','#536B80'
fig=plt.figure(figsize=(7.2,3.40))
ax=fig.add_axes([0,0,1,1],xlim=(0,720),ylim=(340,0))
ax.axis('off')
def note(x,y,label,size=8,c=navy,align='left',bold=False):
    ax.text(x,y,label,fontsize=size,color=c,ha=align,va='center',weight='bold' if bold else 'normal')
def flow(x0,y0,h0,x1,y1,h1,c):
    middle=(x0+x1)/2
    pts=[(x0,y0),(middle,y0),(middle,y1),(x1,y1),(x1,y1+h1),
         (middle,y1+h1),(middle,y0+h0),(x0,y0+h0),(x0,y0)]
    ax.add_patch(PathPatch(Path(pts,[1,4,4,4,2,4,4,4,79]),fc=c,lw=0))
def block(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,color=c,lw=0))
people=v.students.to_numpy().reshape(2,4)
tot=people.sum(0)
assert book.sum()==f and tot[1]==tot[2]
note(4,14,'A   Where the two proposals disagree',9.2,bold=True)
note(410,14,'B   Bookings at risk',9.2,bold=True)
note(4,42,'Original list L',7.9,grey)
note(209,42,'Proposals',7.9,grey)
note(390,42,'On L',7.9,grey,'right')
note(410,42,f'Of {f:,} confirmed appointments',7.9,grey)
ax.plot([400,400],[6,333],color='#CBD9DE',lw=.7)
palette=['#6F8E9F',teal,teal,rust]
fills=['#DCE6ED','#8FD3C7','#8FD3C7','#F0BA99']
k=people[0].sum()
y=63
for i,(num,label) in enumerate(zip(people[0],['Both','LW only','W only','Neither'])):
    dest=[63,184,208,237][i]
    size=num*151/k
    flow(65,y,size,196,dest,size,fills[i])
    block(58,y,7,size,palette[i])
    block(196,dest,7,size,palette[i])
    middle=dest+size/2
    note(211,middle,label,8.3,palette[i] if i else navy,bold=True)
    note(388,middle,f'{num:,}',8.6,navy,'right',True)
    y+=size
note(4,137,f'{k:,}',8.7,bold=True)
note(4,154,'places',7.7,grey)
note(4,287,f'{people[0,1:3].sum():,} original members on just one proposal',8.2,teal,bold=True)
note(4,313,f'{tot[1]+tot[2]:,} disagreements across the cohort',8.1,navy)
note(411,78,f'{book[0]:,} retained on both',9,navy,bold=True)
note(709,78,f'{n} to check',8.5,rust,'right',True)
block(411,98,298,13,'#DCE6ED')
block(709-298*n/f,98,298*n/f,13,rust)
for x0,x1 in [(709-298*n/f,412),(709,709)]:
    ax.plot([x0,x1],[115,159],color='#90A6B0',ls='--',lw=.9)
note(411,126,f'Detail of the {n} bookings',7.7,grey)
x0=411
for value,color in zip(book[1:],[teal,'#33647E',rust]):
    width=298*value/n
    block(x0,165,width-1,34,color)
    note(x0+width/2,182,str(value),9,'white','center',True)
    x0+=width
for idx,(label,color) in enumerate(zip(['LW only','W only','Neither'],[teal,'#33647E',rust])):
    yy=221+idx*24
    block(411,yy-5,9,9,color)
    note(429,yy,label,8.1)
    note(708,yy,[f'W omits {book[1]}',f'LW omits {book[2]}',f'Both omit {book[3]}'][idx],8.1,color,'right',True)
note(411,313,f'{book[1]+book[2]} on one proposal  ·  {book[3]} on neither',8,navy,bold=True)
save_figure(fig,'1')
plt.close(fig)
