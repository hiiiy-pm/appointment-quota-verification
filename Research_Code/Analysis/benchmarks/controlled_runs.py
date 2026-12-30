"""Balanced order trials and solver experiments on the five 32 by 400 systems."""
from pathlib import Path
import csv
import ctypes
import hashlib
import json
import os
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CPUS = (-1, 6, 19, 19, 6, -1)


def select_cpu(requested):
    if requested < 0:
        return -1
    if sys.platform == 'win32':
        if ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1),
                                                        ctypes.c_size_t(1 << requested)):
            return requested
    elif hasattr(os, 'sched_setaffinity'):
        try:
            os.sched_setaffinity(0, {requested})
            return requested
        except OSError:
            pass
    return -1


def current():
    if sys.platform == 'win32':
        return ctypes.windll.kernel32.GetCurrentProcessorNumber()
    return -1


def timing(block, cpu):
    from balanced import pairs, single, group
    trials = [(n, mode, i) for n, mode in [(4,'one'),(4,'near'),(16,'one'),
              (32,'one'),(10000,'1')] for i in range(20 if n == 10000 else 10)]
    random.Random(912871+block).shuffle(trials)
    values = []
    for n, mode, i in trials:
        run = single(n,i) if n == 10000 else group(n,i,single_target=(mode=='one'))
        names, bench, solve, ref, saved, oa, ob = run
        if mode == 'one':
            assert oa == ob
        for method in names:
            bench(method)
            assert solve(method) == ref
        for j, flip in enumerate(pairs(block,n*100+i+(20 if mode=='one' else 0))):
            order = names[::-1] if flip else names
            measurements = [bench(m) for m in order]
            for pos, method in enumerate(order):
                count = 6 if n > 100 else 40
                t = time.perf_counter_ns()
                for _ in range(count):
                    result = solve(method)
                isolated = (time.perf_counter_ns()-t)/(1e6*count)
                assert result == ref
                values.append([block,cpu,n,mode,i,j,pos+1,method,*measurements[pos],
                               isolated,saved,oa,ob])
    assert len(values) == 2400
    return values


def integer(seed, limit, cpu):
    import scale
    pools, e, q = scale.case(32,400,seed)
    fingerprint = hashlib.sha256(json.dumps(pools).encode()).hexdigest()
    with (ROOT/'scale.csv').open(newline='') as stream:
        truth, = [int(r['cost']) for r in csv.DictReader(stream) if
                  (r['p'],r['n'],r['seed'],r['method']) == ('32','400',str(seed),'DP')]
    t = time.perf_counter()
    offset, pos, model = scale.build_model(pools,q)
    build = time.perf_counter()-t
    options = {'mip_rel_gap':0.0}
    if limit:
        options['time_limit'] = float(limit)
    else:
        options['disp'] = True
    start = current()
    process = time.process_time()
    t = time.perf_counter()
    sol = scale.milp(**model,options=options)
    sec = time.perf_counter()-t
    used = time.process_time()-process
    end = current()
    assert sol.status in (0,1)
    cost = bound = gap = nodes = None
    if sol.x is not None:
        cost = int(offset+round(sol.fun))
        steps = scale.convert(pools,pos,sol.x)
        visits = scale.replay(pools,steps)
        assert len(steps) == cost >= truth and (visits[0],visits[-1]) == (e,q)
        bound = float(offset+sol.mip_dual_bound)
        gap = cost-bound
        nodes = int(sol.mip_node_count)
        assert bound <= truth+1.e-6
    if sol.status == 0:
        assert cost == truth and abs(gap) < 1.e-5
    if not limit:
        assert sol.status == 0
        return [seed,e,q,sol.status,truth,cost,bound,nodes,build,sec,used,sol.message,fingerprint]
    return [seed,limit,cpu,start,end,e,q,truth,sol.status,cost,bound,gap,nodes,sec*1000,
            int(sol.status==0 and sec<=limit),sol.message,fingerprint]


def call(*args):
    data = subprocess.check_output([sys.executable,'-B','-u',__file__,*map(str,args)])
    lines = data.decode('utf8',errors='replace').splitlines()
    return json.loads(next(x[7:] for x in lines if x.startswith('RESULT ')))


def measure():
    with (ROOT/'paired_runs.csv').open('x',newline='') as f:
        out = csv.writer(f)
        out.writerow('block affinity n mode seed pair place method total common work isolated saved opsA opsB'.split())
        for block, cpu in enumerate(CPUS,11):
            out.writerows(call('pairs',block,cpu))
            f.flush()
    settings = [(2,-1),(5,-1),(5,6),(5,19),(12,-1),(5,-1)]
    plan = [(i,t,c,j) for i in range(5) for j,(t,c) in enumerate(settings)]
    random.Random(389003).shuffle(plan)
    with (ROOT/'solver_runs.csv').open('x',newline='') as f:
        out = csv.writer(f)
        out.writerow(('seq block seed limit affinity cpu_start cpu_end start target dp status '
                      'cost bound gap nodes solve_ms strict message input_id').split())
        for k,(seed,limit,cpu,block) in enumerate(plan):
            out.writerow([k,block,*call('solver',seed,limit,cpu)])
            f.flush()
    with (ROOT/'no_budget.csv').open('x',newline='') as f:
        out = csv.writer(f)
        out.writerow('seed start target status dp cost bound nodes build_s solve_s process_s message input_id'.split())
        for i in [0,2,3,1,4]:
            out.writerow(call('solver',i,0,-1))
            f.flush()


if __name__ == '__main__':
    if len(sys.argv) == 1:
        measure()
    else:
        cpu = select_cpu(int(sys.argv[-1]))
        data = timing(int(sys.argv[2]),cpu) if sys.argv[1]=='pairs' else integer(
            int(sys.argv[2]),int(sys.argv[3]),cpu)
        print('RESULT '+json.dumps(data),flush=True)
