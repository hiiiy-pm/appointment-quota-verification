"""Same-instance comparison with separate, freshly imported worker processes."""
import sys, subprocess, random, csv, platform, json, math
from pathlib import Path
from time import perf_counter_ns as tick
import scipy
from seat_model import build_model,milp
from swap_paths import entry,forward,traceback_path,replay
from disjoint_pools import local
from batch_costs import indexed
LIMIT=5.0

def peak():
    if sys.platform=='win32':
        import ctypes as c
        class Counters(c.Structure):
            _fields_=[('size',c.c_uint32),('faults',c.c_uint32),('maxrss',c.c_size_t),('other',c.c_size_t*7)]
        mem=Counters()
        assert c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1),c.byref(mem),c.sizeof(mem))
        return mem.maxrss/2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)

def case(p,n,seed):
    rng=random.Random(47000000+n*1000+p*10+seed)
    pools=[]
    for _ in range(p):
        row=list('C'*(n//10)+'H'*(n//10)+'O'*(4*n//10)+'N'*(4*n//10))
        rng.shuffle(row)
        pools.append((''.join(row),2*n//5))
    _,initial,ranges=indexed(pools)
    e=sum(initial)
    low=sum(x for x,y in ranges)
    high=sum(y for x,y in ranges)
    end=high if high-e>=e-low else low
    q=e+(1 if end>e else -1)*((abs(end-e)+1)//2)
    assert e!=q
    return pools,e,q

def convert(pools,positions,x):
    steps=[]
    for i,((row,k),idx) in enumerate(zip(pools,positions),1):
        old={j for j,z in enumerate(row,1) if z=='H'}
        new={j for j,z in enumerate(row,1) if z in 'HO' and x[idx[j-1]]>.5}
        assert len(old)==len(new)
        steps.extend((i,u,v) for u,v in zip(sorted(old-new),sorted(new-old)))
    return steps

def worker(p,n,seed,method):
    pools,e,q=case(p,n,seed)
    status='optimal'
    gap=0
    pre=peak()
    t=tick()
    if method=='DP':
        rows=[local(pool) for pool in pools]
        current=[entry(*pool) for pool in pools]
        a=tick()
        cost,history=forward(rows,current,q)
        b=tick()
        path=traceback_path(pools,rows,current,q,cost,history)
    else:
        offset,positions,model=build_model(pools,q)
        a=tick()
        sol=milp(**model,options={'time_limit':LIMIT,'mip_rel_gap':0.0})
        b=tick()
        assert sol.status in (0,1),sol.message
        status='optimal' if sol.status==0 else 'limit'
        gap=None if sol.x is None else abs(sol.fun-sol.mip_dual_bound)
        cost=None if sol.x is None else offset+round(sol.fun)
        path=None if sol.x is None else convert(pools,positions,sol.x)
    c=tick()
    mem=peak()
    start=tick()
    if path is not None:
        history=replay(pools,path)
        assert len(path)==cost and (history[0],history[-1])==(e,q)
    finish=tick()
    return [p,n,seed,e,q,method,status,cost,gap,(a-t)/1e6,(b-a)/1e6,(c-b)/1e6,
            (c-t)/1e6,(finish-start)/1e6 if path is not None else None,pre,mem,peak()]

def main():
    rng=random.Random(4711)
    cases=[(p,n,j) for p in (2,8,32) for n in (100,400,1000) for j in range(5)]
    rng.shuffle(cases)
    Path('scale_host.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),
        scipy=scipy.__version__,solver_limit_s=LIMIT,processor=platform.processor())))
    with open('scale.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('p n seed start target method status cost absolute_gap setup solve path total replay pre_peak peak replay_peak'.split())
        for terms in cases:
            methods=['DP','IP']
            rng.shuffle(methods)
            results={}
            for method in methods:
                r=json.loads(subprocess.check_output([sys.executable,'-B',__file__,*map(str,terms),method]))
                w.writerow(r)
                results[method]=r
            x,y=results['DP'],results['IP']
            assert x[:5]==y[:5] and (y[7] is None or x[7]<=y[7])
            if y[6]=='optimal':assert x[7]==y[7]
            print(*terms,x[7],y[6],y[7],round(x[12],2),round(y[12],2),flush=True)
            f.flush()
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:print(json.dumps(worker(*map(int,sys.argv[1:4]),sys.argv[4])))

