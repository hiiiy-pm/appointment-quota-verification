"""Run the order and time-budget controls or summarise recorded trials."""
import csv
import json
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def balanced_single(block):
    from balanced import group, pairs
    inputs = list(range(10))
    random.Random(7689+block).shuffle(inputs)
    with open(f'single{block}.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('block n seed pair place method total common work isolated saved opsA opsB'.split())
        for i in inputs:
            names, bench, solve, ref, saved, left, right = group(4,i,single_target=True)
            for name in names:
                bench(name)
                assert solve(name)==ref
            for j,flip in enumerate(pairs(block,400+i)):
                seq = names[::-1] if flip else names
                measures = [bench(name) for name in seq]
                for k,name in enumerate(seq):
                    t = perf_counter_ns()
                    for _ in range(40):
                        value = solve(name)
                    isolated = (perf_counter_ns()-t)/4.e7
                    assert value==ref
                    writer.writerow([block,4,i,j,k+1,name,*measures[k],isolated,saved,left,right])


def extra():
    import workload
    for j in (1,2,3):
        subprocess.run([sys.executable,'-B',__file__,'single',str(j)],check=True)
    with open('early.csv','w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('seed pair flip method ms10 ms100'.split())
        for i in range(12):
            a = workload.trace(i,80,'near')
            c = workload.trace(i,80,'reorder')
            assert a[:-1]==c[:-1] and a[-1][:10]==c[-1][:10]
            for cls in [workload.Fill,workload.Scan]:
                workload.trial(cls,c)
            flips = [0,1]*30
            random.Random(1089+i).shuffle(flips)
            for j,flip in enumerate(flips):
                classes = [workload.Fill,workload.Scan]
                for cls in (classes[::-1] if flip else classes):
                    writer.writerow([i,j,flip,cls.__name__,*workload.trial(cls,c)[-2:]])
    design = [(i,k) for i in range(5) for k in [2,8]]
    random.Random(1357911).shuffle(design)
    reference = pd.read_csv('scale_check.csv').query('p==8 and n==1000').set_index('seed')
    with open('limits.csv','w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('seed seconds optimum status incumbent gap solve_ms'.split())
        for i,k in design:
            x = json.loads(subprocess.check_output([sys.executable,'-B',__file__,'limit',str(i),str(k)]))
            truth = reference.loc[i]
            assert x[:5]==[8,1000,i,truth.start,truth.target]
            assert x[7] is None or x[7]>=truth.optimum
            if x[6]=='optimal':
                assert x[7]==truth.optimum
            writer.writerow([i,k,truth.optimum,x[6],x[7],x[8],x[10]])


def interval(frame,a,b,metric):
    x = frame.groupby(['seed','method'])[metric].median().unstack()[[a,b]].values
    assert np.isfinite(x).all()
    ix = np.random.default_rng(891715).integers(0,len(x),size=(20000,len(x)))
    m = np.median(x[ix],axis=1)
    low,high = np.quantile(m[:,1]-m[:,0],[.025,.975])
    diff = np.median(x[:,1])-np.median(x[:,0])
    return [float(t*1000) for t in (diff,low,high)]


def read(folder,name):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def summary(base, follow, dest):
    from scaling_check import check
    old = base/'performance'
    ranks = read(dest,'performance_order') if (dest/'performance_order.csv').exists() else None
    if ranks is None:
        ranks = read(base/'output','performance_order')
    initial = ranks[ranks.run!='Local'].pivot(index=['task','n','workload'],columns='run',values='minimum')
    sample = read(follow,'sessions')
    sample = sample[sample.rep!='memory'].copy()
    batch = read(follow,'batch_timings')
    assert len(batch)==810 and len(initial)==33
    ranking = []
    for key,row in initial.iterrows():
        task,n,load = key
        if task=='single':
            data = sample[sample.n==n]
            metric = 'ms'+str(load)
        else:
            data = batch[(batch.p==n)&(batch['mode']==load)]
            metric = 'total_ms'
        means = data.groupby(['seed','method'])[metric].median().unstack().median().sort_values()
        winner = means.index[0]
        ranking.append([*key,*row,winner,row.Linux!=winner,len(set(row)|{winner})>1])
    matrix = pd.DataFrame(ranking,columns=['task','n','workload',*initial.columns,'replication','changed','union'])
    matrix.to_csv(dest/'replication_minima.csv',index=False)

    effects = []
    for n,mode,other in [(4,'near','full'),(4,'one','repeat'),(32,'one','repeat')]:
        pair = batch[(batch.p==n)&(batch['mode']==mode)&(batch.method.isin(['batch',other]))].copy()
        pair['equal'] = pair.total_ms-pair.setup_ms+pair.groupby(['seed','rep']).setup_ms.transform('mean')
        between = 100*(pair.setup_ms/pair.total_ms).median()
        prefix = 'single' if (n,mode)==(4,'one') else 'block'
        df = pd.concat([read(follow,prefix+str(j)) for j in range(1,4)])
        df = df[df.n==n].copy()
        assert len(df)==1200 and (df.groupby(['block','seed','method','place']).size()==10).all()
        record = [n,mode,other,*interval(pair,'batch',other,'total_ms'),between,
                  interval(pair,'batch',other,'equal')[0],*interval(df,'batch',other,'total')]
        for first in ['batch',other]:
            keys = ['block','seed','pair']
            sub = df.merge(df[(df.place==1)&(df.method==first)][keys],on=keys)
            assert len(sub)==600
            record.append(interval(sub,'batch',other,'total')[0])
        effects.append(record)
    pd.DataFrame(effects,columns='p workload other gap low high setup_pct equal balanced lower upper batch_first other_first'.split()).to_csv(dest/'order_effects.csv',index=False)

    streams = []
    latest = follow if (follow/'streams.csv').exists() else follow/'stress_trials'
    for series,folder in [('Original',old),('Repeat',latest),('Balanced',follow)]:
        if series=='Balanced':
            x = read(folder,'early')
            assert len(x)==1440 and (x.groupby(['seed','flip','method']).size()==30).all()
        else:
            x = read(folder,'streams').query('percent==80 and mode=="reorder"')
        streams.append([series,*interval(x,'Fill','Scan','ms10'),*interval(x,'Fill','Scan','ms100')])
    pd.DataFrame(streams,columns='series gap10 low10 high10 gap100 low100 high100'.split()).to_csv(dest/'early_order.csv',index=False)

    reference = check(old/'scale.csv')
    now = check(follow/'scale.csv')
    keys = ['p','n','seed','start','target','optimum']
    merged = reference.merge(now,on=keys,validate='1:1',suffixes=('_original','_repeat'))
    assert len(merged)==45
    merged.to_csv(dest/'certificates.csv',index=False)
    controls = read(follow,'limits')
    assert sorted(zip(controls.seed,controls.seconds))==[(i,t) for i in range(5) for t in [2,8]]
    values = now.query('p==8 and n==1000').set_index('seed').optimum
    assert all(controls.optimum==controls.seed.map(values))
    for r in controls.itertuples():
        assert r.status in ['optimal','limit'] and (r.status!='optimal' or r.incumbent==r.optimum)
        assert pd.isna(r.incumbent) or r.incumbent>=r.optimum
    sub = []
    for label,folder in [('Original',old),('Repeat',follow)]:
        x = read(folder,'scale').query('p==8 and n==1000 and method=="IP"')
        for r in x.itertuples():
            sub.append([label,r.seed,5,r.status,r.solve])
    for r in controls.itertuples():
        sub.append(['Control',r.seed,r.seconds,r.status,r.solve_ms])
    pd.DataFrame(sub,columns='series seed seconds status elapsed'.split()).to_csv(dest/'limit_profile.csv',index=False)
    print('Different from Linux',matrix.changed.sum(),'union',matrix.union.sum(),
          'certified optima',(now.status=='optimal').sum())


if __name__=='__main__':
    if len(sys.argv)==1:
        summary(ROOT,ROOT/'performance/replication',ROOT/'output')
    elif sys.argv[1]=='single':
        balanced_single(int(sys.argv[2]))
    elif sys.argv[1]=='limit':
        import scale
        scale.LIMIT = float(sys.argv[3])
        print(json.dumps(scale.worker(8,1000,int(sys.argv[2]),'IP')))
    elif sys.argv[1]=='measure':
        extra()
        summary(ROOT.parent/'Analysis',ROOT,ROOT/'summary')
    else:
        raise ValueError(sys.argv[1])
