"""Matched stress trials with changing requests and explicit path reconstruction."""
import csv
import json
import platform
import sys
from pathlib import Path
from random import Random
from time import perf_counter_ns as clock
from sessions import Fill, Scan, Compact, Tree, validate
from batch_costs import generate, indexed, combine, costs
from swap_paths import plan, replay

class Dual:
    """Retain the two Compact instances for a known pair of requests."""
    def __init__(self,order,orig,k,m):
        self.index={u:Compact(order,orig,k,u) for u in (m,m//2)}
    def update(self,person,on):
        for obj in self.index.values():
            obj.update(person,on)
    def query(self,k,m):
        return self.index[m].query(k,m)

def trace(seed, fraction, mode, n=2000):
    k=n//10
    h=k*fraction//100
    rng=Random(501200+seed)
    order=list(range(n))
    rng.shuffle(order)
    originals=set(range(k))
    initial=list(range(h))
    holders=initial.copy()
    waiting=list(range(h,k))
    near=round((k-h)*(n-k)/(n-h))
    far=near//2
    shuffler=Random(912000+seed)
    targets=Random(770200+seed)
    events=[]
    current=order
    held=set(initial)
    for i in range(50):
        a=rng.randrange(h)
        b=rng.randrange(k-h)
        for person,on in [(holders[a],False),(waiting[b],True)]:
            count=len(events)
            replacement=None
            if mode=='reorder' and count and not count%10:
                replacement=current.copy()
                shuffler.shuffle(replacement)
                current=replacement
            m=far if mode=='far' or (mode=='variable' and count%2) else near
            if mode=='random':
                m=targets.randint(0,k-h)
            (held.add if on else held.remove)(person)
            free=[x for x in current if x not in held][:k-len(held)]
            e=len(set(free)-originals)
            expected='expand' if e<m else 'restrict' if e>m else 'tie'
            events.append((person,on,m,replacement,expected))
        holders[a],waiting[b]=waiting[b],holders[a]
    return order,originals,k,initial,events

def trial(cls,data):
    order,orig,k,initial,events=data
    m=events[0][2]
    def create(o,u,held):
        obj=cls(o,orig,k,u)
        for member in held:obj.update(member,True)
        return obj
    t=clock()
    validate(order,orig,k,m,initial,events)
    validated=clock()
    obj=create(order,m,initial)
    opened=clock()
    events_ns=queries_ns=rebuild_ns=rebuilt=0
    answers=[]
    for num,(person,on,request,replacement,_) in enumerate(events,1):
        changed=replacement is not None
        if changed:order=replacement
        if changed or (cls is Compact and request!=m):
            start=clock()
            if cls in (Scan,Fill):
                obj.order=order
            else:
                obj=create(order,request,sorted(obj.booked))
                rebuilt+=1
            rebuild_ns+=clock()-start
        m=request
        start=clock()
        obj.update(person,on)
        mid=clock()
        answer=obj.query(k,m)
        finish=clock()
        events_ns+=mid-start
        queries_ns+=finish-mid
        answers.append(answer)
        if num==10:ten=clock()-t
    total=clock()-t
    assert answers==[e[4] for e in events]
    return [rebuilt]+[x/1e6 for x in (validated-t,opened-validated,rebuild_ns,events_ns,queries_ns,ten,total)]

def streams(dest):
    with (dest/'streams.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow('percent mode seed rep method rebuilds checks setup rebuild update query ms10 ms100'.split())
        for frac in (20,80):
            for seed in range(12):
                rng=Random(451000+seed+frac)
                for mode in ('near','far','variable','random','reorder'):
                    data=trace(seed,frac,mode)
                    for rep in range(4):
                        jobs=[Fill,Scan,Compact,Tree]
                        if mode=='variable':
                            jobs.append(Dual)
                        rng.shuffle(jobs)
                        for cls in jobs:
                            measures=trial(cls,data)
                            if rep:writer.writerow([frac,mode,seed,rep,cls.__name__,*measures])
                fp.flush()

def paths(dest):
    with (dest/'routes.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow('p seed workload rep initial target moves index_ms value_ms plan_ms replay_ms total_ms'.split())
        for p in (4,16,32):
            for seed in range(10):
                pools=generate(p,seed)
                rows,cur,ranges=indexed(pools)
                current=sum(cur)
                high=sum(b for a,b in ranges)
                oracle=combine(rows)
                rng=Random(881010+seed+p)
                assert high>current
                for rep in range(4):
                    jobs=[('one',current+1),('edge',high)]
                    rng.shuffle(jobs)
                    for name,target in jobs:
                        begin=clock()
                        info=indexed(pools)
                        end_index=clock()
                        value=costs(info,[target],'repeat')[0]
                        end_value=clock()
                        status,steps=plan(pools,target,info[0])
                        end_plan=clock()
                        counts=replay(pools,steps)
                        end_replay=clock()
                        assert status=='reachable' and len(steps)==oracle[target]==value
                        assert counts[0]==current and counts[-1]==target
                        if rep:
                            parts=[end_index-begin,end_value-end_index,end_plan-end_value,
                                   end_replay-end_plan,end_replay-begin]
                            writer.writerow([p,seed,name,rep,current,target,value,*[v/1e6 for v in parts]])
                        del info,steps,counts
                fp.flush()

if __name__=='__main__':
    output=Path(sys.argv[1])
    output.mkdir(exist_ok=False,parents=True)
    streams(output)
    paths(output)
    (output/'system.json').write_text(json.dumps([sys.version,platform.platform(),platform.processor()]))

