"""Min-plus costs across target totals."""
from disjoint_pools import local,combine
from math import inf
from random import Random
import csv,sys,platform,json
from time import perf_counter_ns as tick
from pathlib import Path
from statistics import median

def merge(state,values,limit):
    out=[inf]*min(limit+1,len(state)+len(values)-1)
    for i,a in enumerate(values):
        if i>=len(out):break
        for j in range(min(len(state),len(out)-i)):
            v=state[j]+a
            if v<out[i+j]:out[i+j]=v
    return out

def indexed(pools):
    rows=[local(p) for p in pools]
    current=[next(i for i,d in row.items() if not d) for row in rows]
    ranges=[(min(i for i,d in row.items() if d!=inf),max(i for i,d in row.items() if d!=inf)) for row in rows]
    return rows,current,ranges

def costs(index,targets,method):
    rows,current,ranges=index
    e=sum(current);lo=sum(r[0] for r in ranges);hi=sum(r[1] for r in ranges)
    if method=='full':
        v=[0]
        for row,(a,b) in zip(rows,ranges):
            v=merge(v,[row[i] for i in range(a,b+1)],hi-lo)
        return [v[t-lo] if lo<=t<=hi else inf for t in targets]
    def directed(sign,g):
        if not g:return [0]
        v=[0]
        for row,h,(a,b) in zip(rows,current,ranges):
            jmax=min(g,b-h if sign==1 else h-a)
            v=merge(v,[row[h+sign*j] for j in range(jmax+1)],g)
        return v
    if method=='repeat':
        return [directed(1 if t>=e else -1,abs(t-e))[-1] if lo<=t<=hi else inf for t in targets]
    if method!='batch':raise ValueError(method)
    up=directed(1,max([0]+[t-e for t in targets if e<t<=hi]))
    down=directed(-1,max([0]+[e-t for t in targets if lo<=t<e]))
    return [(up[t-e] if t>=e else down[e-t]) if lo<=t<=hi else inf for t in targets]

def generate(p,seed):
    rng=Random(590000+seed+100*p)
    pools=[]
    for _ in range(p):
        labels=list('C'*10+'H'*10+'O'*40+'N'*40)
        rng.shuffle(labels);pools.append((''.join(labels),40))
    return pools

def benchmark():
    with open('batch_timings.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('p seed mode lo current hi first last targets rep method setup_ms total_ms'.split())
        for p in (4,16,32):
            for seed in range(10):
                pools=generate(p,seed)
                rows,cur,ranges=indexed(pools)
                e=sum(cur);lo=sum(a for a,b in ranges);hi=sum(b for a,b in ranges)
                oracle=combine(rows)
                rng=Random(791+p*1000+seed)
                for mode,targets in [('one',[e+1]),('near',list(range(e-5,e+6))),('span',sorted(set(round(lo+(hi-lo)*i/10) for i in range(11))))]:
                    ref=[oracle.get(t,inf) for t in targets]
                    for rep in range(4):
                        jobs=['full','repeat','batch'];rng.shuffle(jobs)
                        for method in jobs:
                            start=tick()
                            idx=indexed(pools)
                            mid=tick()
                            result=costs(idx,targets,method)
                            end=tick()
                            if result!=ref:raise ValueError((p,seed,mode,method))
                            if rep:w.writerow([p,seed,mode,lo,e,hi,targets[0],targets[-1],len(targets),rep,method,(mid-start)/1e6,(end-start)/1e6])
                            del idx,result
                fp.flush()
    Path('batch_host.json').write_text(json.dumps([sys.version,platform.platform()]))
def summary():
    rows=list(csv.DictReader(open('batch_timings.csv')))
    assert len(rows)==810
    for p in (4,16,32):
        for mode in ['one','near','span']:
            subset=[x for x in rows if int(x['p'])==p and x['mode']==mode]
            print(p,mode,'targets',sorted(set(int(x['targets']) for x in subset)),'outside',sum(int(x['lo'])>int(x['first']) or int(x['hi'])<int(x['last']) for x in subset)//9)
            for method in ['full','repeat','batch']:
                v=[median(float(x['total_ms']) for x in subset if x['method']==method and int(x['seed'])==i) for i in range(10)]
                print(method,*[round(x,4) for x in (min(v),median(v),max(v))])
if __name__=='__main__':
    if '--run' in sys.argv:benchmark()
    summary()
