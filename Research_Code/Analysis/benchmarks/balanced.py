"""Balanced timing pairs with prepared-state and operation checks."""
import sys,csv,random,platform
from time import perf_counter_ns as clock
from math import inf
import sessions as s, batch_costs as b
s.cuts=(1,)
def pairs(block,key):
    rng=random.Random(12781+block*389+key)
    sequence=[0,1]*10
    rng.shuffle(sequence)
    return sequence
def single(n,seed):
    data=s.trace(n,seed)
    rank,orig,k,m,held,events=data
    h=set(held);assert not events[0][1];h.remove(events[0][0])
    free=k-len(h)
    queue=[i for i in rank if i not in h][:free]
    e=sum(i not in orig for i in queue)
    ref='restrict' if e>m else 'expand' if e<m else 'tie'
    saved=0
    t=0
    for j,i in enumerate(queue):
        t+=i not in orig
        if t>m or t+free-1-j<m:
            saved=rank.index(queue[-1])-rank.index(i);break
    methods={'Fill':s.Fill,'Scan':s.Scan}
    agents={}
    for name,cls in methods.items():
        obj=cls(rank,orig,k,m)
        for i in held:obj.update(i,True)
        obj.update(*events[0]);agents[name]=obj
    def bench(name):
        ans,z,_=s.test(methods[name],data)
        assert ans==[ref]
        return z[3],z[0]+z[1],z[2]
    def solve(name):return agents[name].query(k,m)
    return list(methods),bench,solve,ref,saved,0,0
def group(n,seed,single_target=False):
    pools=b.generate(n,seed)
    idx=b.indexed(pools)
    e=sum(idx[1])
    targets=list(range(e-5,e+6)) if n==4 and not single_target else [e+1]
    oracle=b.combine(idx[0]);ref=[oracle.get(i,inf) for i in targets]
    methods=['batch','full' if n==4 and not single_target else 'repeat']
    def bench(name):
        start=clock();ix=b.indexed(pools);end=clock()
        ans=b.costs(ix,targets,name);stop=clock()
        assert ans==ref
        return (stop-start)/1e6,(end-start)/1e6,(stop-end)/1e6
    def solve(name):return b.costs(idx,targets,name)
    visits=[]
    original=b.merge
    for method in methods:
        count=[]
        def counted(v,w,g):
            out=original(v,w,g)
            count.append(sum(min(len(v),len(out)-i) for i in range(min(len(out),len(w)))))
            return out
        try:
            b.merge=counted
            assert solve(method)==ref
        finally:b.merge=original
        visits.append(sum(count))
    return methods,bench,solve,ref,0,*visits
if __name__=='__main__':
    block=int(sys.argv[1])
    with open('block%d.csv'%block,'w',newline='') as h:
        w=csv.writer(h);w.writerow('block,n,seed,pair,place,method,total,common,work,isolated,saved,opsA,opsB'.split(','))
        inputs=[(n,i) for n in (10000,50000,4,32) for i in range(20 if n>100 else 10)]
        random.Random(7689+block).shuffle(inputs)
        for n,i in inputs:
            names,bench,solve,ref,saved,opsA,opsB=(single if n>100 else group)(n,i)
            for name in names:
                bench(name);assert solve(name)==ref
            for j,flip in enumerate(pairs(block,n*100+i)):
                seq=names[::-1] if flip else names
                times=[bench(name) for name in seq]
                for place,name in enumerate(seq):
                    reps=40 if n<100 else 6
                    t=clock()
                    for _ in range(reps):result=solve(name)
                    val=(clock()-t)/(reps*1e6)
                    assert result==ref
                    w.writerow([block,n,i,j,place+1,name,*times[place],val,saved,opsA,opsB])
            h.flush()
    print(platform.platform(),sys.version,block,'passed')

