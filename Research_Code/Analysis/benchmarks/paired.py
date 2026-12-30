"""Within-input AB/BA tests of the two close timing comparisons."""
from pathlib import Path
import sys,csv,random,time,platform
from time import perf_counter_ns as clock
base=Path(__file__).resolve().parent

import sessions as s
import batch_costs as b
def save(name,data):
    with (base/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def order(seed):
    seq=[0,1]*10
    random.Random(seed+39231).shuffle(seq)
    return seq
def pair(seed,orderid,names):
    return names if orderid==0 else names[::-1]
def first_event():
    out=[]; counts=[]
    s.cuts=(1,)
    for seed in range(20):
        data=s.trace(50000,seed)
        ranking,orig,k,m,initial,events=data
        booked=set(initial)
        assert not events[0][1]
        booked.remove(events[0][0])
        left=k-len(booked); entrants=scan_steps=0
        for pos,person in enumerate(ranking,1):
            if person in booked:continue
            left-=1
            entrants+=person not in orig
            if not scan_steps and (entrants>m or entrants+left<m or left==0):scan_steps=pos
            if not left:break
        ref='restrict' if entrants>m else 'expand' if entrants<m else 'tie'
        counts.append(dict(seed=seed,k=k,target=m,delivered=entrants,fill_positions=pos,scan_positions=scan_steps,positions_saved=pos-scan_steps))
        methods=[s.Fill,s.Scan]
        prepared={}
        for cls in methods:
            result,_,_=s.test(cls,data)
            assert result==[ref]
            agent=cls(ranking,orig,k,m)
            for x in initial:agent.update(x,True)
            agent.update(*events[0])
            assert agent.query(k,m)==ref
            prepared[cls]=agent
        for j,o in enumerate(order(seed)):
            sequence=pair(seed,o,methods)
            for ix,cls in enumerate(sequence):
                answer,t,_=s.test(cls,data)
                assert answer==[ref]
                out.append(dict(seed=seed,pair=j,position=ix+1,method=cls.__name__,total=t[3],validation=t[0],setup=t[1],event=t[2]))
            for cls in sequence:
                obj=prepared[cls]
                start=clock()
                for _ in range(20):result=obj.query(k,m)
                per=(clock()-start)/20e6
                assert result==ref
                out[-2+sequence.index(cls)]['prepared_query']=per
        print('single',seed,flush=True)
    save('first_event.csv',out);save('positions.csv',counts)
def multi():
    stats=[]
    for seed in range(10):
        pools=b.generate(32,seed)
        idx=b.indexed(pools)
        e=sum(idx[1]);target=[e+1]
        ref=b.costs(idx,target,'full')
        assert ref==[b.combine(idx[0])[e+1]]
        for method in ('repeat','batch'):assert b.costs(idx,target,method)==ref
        for j,o in enumerate(order(100+seed)):
            seq=pair(seed,o,['repeat','batch'])
            for ix,method in enumerate(seq):
                start=clock();fresh=b.indexed(pools);mid=clock()
                result=b.costs(fresh,target,method);end=clock()
                assert result==ref
                del fresh,result
                stats.append(dict(seed=seed,pair=j,position=ix+1,method=method,total=(end-start)/1e6,setup=(mid-start)/1e6,solve=(end-mid)/1e6))
            for method in seq:
                start=clock()
                for _ in range(150):result=b.costs(idx,target,method)
                per=(clock()-start)/150e6
                assert result==ref
                stats[-2+seq.index(method)]['shared_index']=per
        print('multi',seed,flush=True)
    save('one_target.csv',stats)
if __name__=='__main__':
    print(time.ctime(),sys.version,platform.platform(),flush=True)
    first_event()
    multi()
    print('PAIRS OK',time.ctime())

