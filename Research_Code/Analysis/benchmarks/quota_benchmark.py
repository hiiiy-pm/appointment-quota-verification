"""Scan and indexed data structures for the single-pool benchmarks."""
from boundary_check import full
from itertools import product

class Scan:
    def __init__(self,order,original,k,m):
        self.order=order
        self.orig=original
        self.booked=set()
        self.k=k
    def update(self,x,on):
        if x not in self.orig or (x in self.booked)==on: raise ValueError
        (self.booked.add if on else self.booked.remove)(x)
    def query(self,k,m):
        if not 0<=m<=k<=len(self.order): raise ValueError
        left=k-len(self.booked)
        if m>left or k-m>len(self.orig) or m>len(self.order)-len(self.orig): return 'infeasible'
        e=0
        if left:
            for x in self.order:
                if x in self.booked: continue
                left-=1
                e+=x not in self.orig
                if e>m: return 'restrict'
                if e+left<m: return 'expand'
                if not left: break
        return 'expand' if e<m else 'tie'

class Indexed(Scan):
    def __init__(self,order,original,k,m):
        super().__init__(order,original,k,m)
        self.rank={x:i for i,x in enumerate(order,1)}
        if len(self.rank)!=len(order) or not original<=self.rank.keys(): raise ValueError
        self.new=[i for i,x in enumerate(order,1) if x not in original]
        self.tree=[0]*(len(order)+1)
    def update(self,x,on):
        super().update(x,on)
        i=self.rank[x]
        delta=1 if on else -1
        while i<len(self.tree):
            self.tree[i]+=delta
            i+=i&-i
    def required(self,j):
        if not 1<=j<=len(self.new): raise ValueError
        r=self.new[j-1]
        i=r
        below=len(self.booked)
        while i:
            below-=self.tree[i]
            i-=i&-i
        return r+below
    def query(self,k,m):
        if not 0<=m<=k<=len(self.order): raise ValueError
        if m>k-len(self.booked) or k-m>len(self.orig) or m>len(self.new):return 'infeasible'
        if m and self.required(m)>k:return 'expand'
        if m<len(self.new) and self.required(m+1)<=k:return 'restrict'
        return 'tie'

from bisect import bisect_left, insort

class SortedRanks(Indexed):
    """Same queries, using a sorted Python list of booked ranks."""
    def __init__(self,order,original,k,m):
        Scan.__init__(self,order,original,k,m)
        self.rank={x:i for i,x in enumerate(order,1)}
        if len(self.rank)!=len(order) or not original<=self.rank.keys(): raise ValueError
        self.new=[i for i,x in enumerate(order,1) if x not in original]
        self.held=[]
    def update(self,x,on):
        Scan.update(self,x,on)
        r=self.rank[x]
        if on: insort(self.held,r)
        else: self.held.pop(bisect_left(self.held,r))
    def required(self,j):
        r=self.new[j-1]
        return r+len(self.held)-bisect_left(self.held,r)

def check():
    states=changes=0
    for n in range(1,8):
        order=list(range(n))
        for labels in product('NOB',repeat=n):
            orig={x for x in order if labels[x]!='N'}
            booked={x for x in order if labels[x]=='B'}
            a,b,c=[cl(order,orig,n,0) for cl in (Scan,Indexed,SortedRanks)]
            for x in booked:
                a.update(x,True); b.update(x,True);c.update(x,True)
            for k in range(max(len(booked),1),n+1):
                for m in range(k+1):
                    ref=full(order,orig,booked,k,m)
                    if not a.query(k,m)==b.query(k,m)==c.query(k,m)==ref:raise AssertionError((labels,k,m))
                    states+=1
                    for x in orig:
                        on=x not in booked
                        if on and len(booked)==k:continue
                        for algo in (a,b,c):algo.update(x,on)
                        if not a.query(k,m)==b.query(k,m)==c.query(k,m)==full(order,orig,booked^{x},k,m):raise AssertionError((labels,k,m,x))
                        for algo in (a,b,c):algo.update(x,not on)
                        if not a.query(k,m)==b.query(k,m)==c.query(k,m)==ref:raise AssertionError('rollback')
                        changes+=1
    print('states',states,'changes',changes,'rollbacks',changes,'mismatches 0')

if __name__ == '__main__':
    check()
