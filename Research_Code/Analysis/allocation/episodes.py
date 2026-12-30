"""Synthetic changes to a ranked appointment list."""
import csv, random
from collections import Counter
from sessions import Compact
from boundary_check import full
def simulate(seed):
    rng=random.Random(8700+seed)
    o=list(range(200));rng.shuffle(o)
    a=set(range(60)); h=set(range(10))
    k=50;m=18
    def rebuild():
        obj=Compact(o,a,k,m)
        for x in sorted(h):obj.update(x,True)
        return obj
    q=rebuild()
    for stage in range(10):
        for event in ['confirm']*6+['cancel']*4+['cut','restore','exit','rerank']:
            stale=''
            if event=='confirm':
                x=rng.choice(sorted(a-h));h.add(x);q.update(x,True)
            elif event=='cancel':
                x=rng.choice(sorted(h));h.remove(x);q.update(x,False)
            elif event=='cut':k=len(h)+m-1
            elif event=='restore':k=50
            else:
                if event=='exit':
                    x=rng.choice(o);o.remove(x);a.discard(x);h.discard(x)
                else:rng.shuffle(o)
                stale=q.query(k,m)
                q=rebuild()
            result=q.query(k,m)
            if result!=full(o,a,h,k,m):raise AssertionError
            yield seed,stage,event,k,len(h),result,stale
if __name__=='__main__':
    rows=[row for seed in range(20) for row in simulate(seed)]
    with open('episodes.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(('seed','stage','event','capacity','held','fresh','stale'));w.writerows(rows)
    print(len(rows),Counter(r[5] for r in rows),Counter(r[2] for r in rows if r[6] and r[5]!=r[6]))
