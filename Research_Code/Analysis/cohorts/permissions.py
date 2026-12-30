"""Factorial comparison. Keep original core bookings and invitations, vary two permissions."""
from pathlib import Path
from collections import defaultdict
import sys,csv,math
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
from module_replay import load,ranking,split_design
root=Path('.')
def check(term,b,first,order):
    k,design=split_design(b,first,order)
    ids=list(range(len(order)))
    group=b.code_module.to_dict()
    modules=[x[0] for x in design]
    index={j:t for t,j in enumerate(order)}
    local={g:[] for g in modules}
    for i,j in enumerate(order):local[group[j]].append(i)
    capacity={g:c for g,c,_,_ in design}
    orig,core,initial=set(),set(),set()
    for g,c,l,live in design:
        for into,num in ((orig,c),(core,(c+1)//2),(initial,(3*c+3)//4)):
            into.update(index[j] for j in l[:num] if j in index)
    quota=(k+2)//5
    def solve(shared,transfer,q):
        rows=([ids] if shared else list(local.values()))
        caps=[k] if shared else list(capacity.values())
        def count(held):
            seats=set()
            for bucket,size in zip(rows,caps):
                fixed=held.intersection(bucket)
                assert len(fixed)<=size
                seats.update(fixed)
                seats.update([i for i in bucket if i not in held][:size-len(fixed)])
            assert len(seats)==k
            return len(seats-orig)
        before=count(initial)
        costs=[];lo=[];hi=[];integ=[]
        cols=[];rr=[];coef=[];lb=[];ub=[]
        def var(l=0,h=1,c=0,integral=1):
            costs.append(c);lo.append(l);hi.append(h);integ.append(integral)
            return len(costs)-1
        def add(pairs,left,right):
            for j,v in pairs:
                cols.append(j);rr.append(len(lb));coef.append(v)
            lb.append(left);ub.append(right)
        holds={i:var(int(i in core),int(i in orig),-int(i in initial)) for i in ids}
        for bucket in ([ids] if transfer else list(local.values())):
            f=len(initial.intersection(bucket))
            add([(holds[i],1) for i in bucket],f,f)
        entrants=[]
        for bucket,size in zip(rows,caps):
            last=None;chosen=[]
            for j,i in enumerate(bucket):
                h=holds[i]
                if j<size:
                    z=var()
                    if last is not None:add([(z,1),(last,-1)],-np.inf,0)
                    last=z
                    x=var(integral=0)
                    add([(x,1),(z,-1)],0,np.inf)
                    add([(x,1),(h,-1)],0,np.inf)
                    add([(x,1),(z,-1),(h,-1)],-np.inf,0)
                else:x=h
                chosen.append((x,1))
                if i not in orig:entrants.append((x,1))
            add(chosen,size,size)
        add(entrants,q,q)
        A=coo_matrix((coef,(rr,cols)),shape=(len(lb),len(costs))).tocsc()
        ans=milp(costs,integrality=integ,bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lb,ub),options={'mip_rel_gap':0.})
        if ans.status==2:return before,math.inf,0
        assert ans.success and ans.mip_gap<1e-7
        final={i for i in ids if ans.x[holds[i]]>.5}
        assert core<=final<=orig and len(final)==len(initial)
        dist=len(initial-final)
        assert abs(dist-len(initial)-ans.fun)<1e-6 and count(final)==q
        changes=[];old=[];new=[]
        for bucket in local.values():
            a=sorted((initial-final).intersection(bucket));d=sorted((final-initial).intersection(bucket))
            f=min(len(a),len(d));changes.extend(zip(a[:f],d[:f]))
            old+=a[f:];new+=d[f:]
        if not transfer:assert not old and not new
        changes+=list(zip(old,new));held=set(initial);prev=before
        for src,dst in changes:
            held.remove(src);held.add(dst)
            val=count(held)
            assert abs(val-prev)<=1
            prev=val
        assert len(changes)==dist and held==final and prev==q
        return before,dist,len(changes)
    for q in [quota-1,quota,quota+1]+([100] if term=='B' else []):
        for seats,trans in [(0,0),(1,0),(0,1),(1,1)]:
            row=[term,quota,q,seats,trans,*solve(seats,trans,q)]
            yield row
reg,daily=load(Path(sys.argv[1]) if len(sys.argv)>1 else Path('OULAD'))
ref=list(csv.DictReader(open(root/'evidence/module_targets.csv')))
with open('output/ranks/permissions.csv','w',newline='',encoding='utf8') as h:
    writer=csv.writer(h);writer.writerow('term,M,target,shared_seats,cross_module_swaps,entry,cost,replayed'.split(','))
    for term in 'BJ':
        for row in check(term,*ranking(reg,daily,term)):
            t,m,q,u,v,initial,cost,replay=row
            if u==v:
                z,=[x for x in ref if x['term']==t and int(x['target'])==q and x['layout']==('pooled' if u else 'separate')]
                assert (int(z['E']),float(z['cost']))==(initial,cost)
            writer.writerow(row)
            print(*row,flush=True)

