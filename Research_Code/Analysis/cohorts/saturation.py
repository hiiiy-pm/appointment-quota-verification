"""Independent endpoint certificate from prefix requirements under total saturation."""
from pathlib import Path
import sys,csv,math
from module_replay import load,ranking,split_design
data=Path(sys.argv[1]) if len(sys.argv)>1 else Path('OULAD')
b,first,order=ranking(*load(data),'B')
k,design=split_design(b,first,order)
live=set(order)
original=set();protected=set();held=set()
for g,c,j,z in design:
    original.update(set(j[:c])&live)
    protected.update(set(j[:(c+1)//2])&live)
    held.update(set(j[:(3*c+3)//4])&live)
assert k-len(held)==100
def required(seq,q):
    count=0;need=set()
    for x in seq:
        if count==q:break
        if x in original:need.add(x)
        else:count+=1
    return need|protected.intersection(seq)
rows=[]
global_need=required(order,100)
for g,c,j,z in design:
    h=len(held.intersection(z))
    needed=global_need.intersection(z)
    rows.append(['shared',g,100,h,len(needed),len(needed-held)])
assert len(global_need-held)==28 and len(global_need)<=len(held)
assert any(r[4]>r[3] for r in rows)
cur={0:0};valid=True
for g,c,j,z in design:
    choices={}
    h0=len(held.intersection(z))
    for h in range(len(protected.intersection(z)),min(c,len(original.intersection(z)))+1):
        mandatory=required(z,c-h)
        if h==h0:
            rows.append(['separate',g,c-h,h0,len(mandatory),len(mandatory-held)])
            valid=valid and h>=len(mandatory)
        if h<len(mandatory):continue
        keep=min(h0,h-len(mandatory-held))
        choices[h]=h0-keep
    nxt={}
    for x,y in cur.items():
        for h,cost in choices.items():
            nxt[x+h]=min(nxt.get(x+h,math.inf),y+cost)
    cur=nxt
assert not valid and cur[len(held)]==25
with open('output/ranks/saturation.csv','w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow(['seats','module','cut','bookings','required','add']);w.writerows(rows)
print(rows,cur[len(held)],len(global_need-held))

