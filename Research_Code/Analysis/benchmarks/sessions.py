"""Matched fixed-quota sessions. Python standard library, synthetic only."""
from quota_benchmark import Scan,SortedRanks,Indexed
from random import Random
from time import perf_counter_ns as tick
from pathlib import Path
import csv,sys,platform,tracemalloc,json

class Fill(Scan):
    def query(self,k,m):
        left=k-len(self.booked)
        if m>left or k-m>len(self.orig) or m>len(self.order)-len(self.orig):return 'infeasible'
        e=0
        if left:
            for x in self.order:
                if x in self.booked:continue
                e+=x not in self.orig
                left-=1
                if not left:break
        return 'expand' if e<m else 'restrict' if e>m else 'tie'

class Dense(Scan):
    def __init__(self,o,a,k,m):
        super().__init__(o,a,k,m)
        self.rank={x:i for i,x in enumerate(o,1)}
        self.new=[i for i,x in enumerate(o,1) if x not in a]
        self.r=self.new[m-1] if 0<m<=len(self.new) else 0
        self.s=self.new[m] if m<len(self.new) else len(o)+1
        self.u=len(self.new)
        self.b=self.c=0
    def update(self,x,on):
        Scan.update(self,x,on)
        d=1 if on else -1
        i=self.rank[x]
        if i>self.r:self.b+=d
        if i>self.s:self.c+=d
    def query(self,k,m):
        if m>self.u or k-m>len(self.orig) or m>k-len(self.booked):return 'infeasible'
        if m and self.r+self.b>k:return 'expand'
        if m<self.u and self.s+self.c<=k:return 'restrict'
        return 'tie'

class Compact(Dense):
    def __init__(self,o,a,k,m):
        Scan.__init__(self,o,a,k,m)
        self.rank={x:i for i,x in enumerate(o,1) if x in a}
        self.u=len(o)-len(a)
        self.r,self.s=0,len(o)+1
        self.b=self.c=j=0
        for i,x in enumerate(o,1):
            if x not in a:
                j+=1
                if j==m:self.r=i
                if j==m+1:
                    self.s=i
                    break

class List(SortedRanks):
    def __init__(self,o,a,k,m):
        Scan.__init__(self,o,a,k,m)
        self.rank={x:i for i,x in enumerate(o,1) if x in a}
        self.new=[i for i,x in enumerate(o,1) if x not in a]
        self.held=[]

class Tree(Indexed):
    def __init__(self,o,a,k,m):
        Scan.__init__(self,o,a,k,m)
        self.rank={x:i for i,x in enumerate(o,1) if x in a}
        self.new=[i for i,x in enumerate(o,1) if x not in a]
        self.tree=[0]*(len(o)+1)

methods=[Fill,Scan,Dense,Compact,List,Tree]
cuts=(1,10,25,50,100,250,500,1000)
def trace(n,seed):
    rng=Random(5300+n+seed)
    o=list(range(n));rng.shuffle(o)
    k=n//10;m=round(9*k/19);a=set(range(k))
    held=list(range(k//2));free=list(range(k//2,k));ev=[]
    for _ in range(500):
        i=rng.randrange(len(held));j=rng.randrange(len(free))
        ev.extend([(held[i],False),(free[j],True)])
        held[i],free[j]=free[j],held[i]
    return o,a,k,m,range(k//2),ev

def validate(o,a,k,m,h,ev):
    ids=set(o)
    if len(o)!=len(ids) or not a<=ids or not 0<=m<=k<=len(o) or len(set(h))!=len(h) or not set(h)<=a or len(h)>k:raise ValueError

def test(cls,data,mem=False):
    o,a,k,m,h,ev=data
    out=[];times=[]
    t=tick();validate(*data);t1=tick()
    if mem:tracemalloc.start()
    obj=cls(o,a,k,m)
    for x in h:obj.update(x,True)
    t2=tick()
    prev=0
    for cut in cuts:
        for i in range(prev,cut):
            x,on=ev[i];obj.update(x,on);out.append(obj.query(k,m))
        times.append(tick()-t);prev=cut
    peak=0
    if mem:
        peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    return out,[(t1-t)/1e6,(t2-t1)/1e6,(times[-1]-(t2-t))/1e6]+[v/1e6 for v in times],peak

def main():
    with open('sessions.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['n','seed','rep','method','validation_ms','setup_ms','events_ms']+['ms'+str(x) for x in cuts]+['peak_bytes'])
        for n in [1000,10000,50000]:
            for seed in range(20):
                data=trace(n,seed)
                ref=None;rng=Random(95500+n+seed)
                for rep in range(4):
                    jobs=methods.copy();rng.shuffle(jobs)
                    for cls in jobs:
                        out,t,_=test(cls,data)
                        if ref is None:ref=out
                        if ref!=out:raise AssertionError((n,seed,rep,cls))
                        if rep:w.writerow([n,seed,rep,cls.__name__,*t,''])
                if seed<5:
                    for cls in methods[2:]+[Scan]:
                        out,_,peak=test(cls,data,True)
                        if out!=ref:raise AssertionError
                        w.writerow([n,seed,'memory',cls.__name__]+['']*11+[peak])
                f.flush();print(n,seed,flush=True)
    Path('host.json').write_text(json.dumps([sys.version,platform.platform()]))
if __name__=='__main__':main()
