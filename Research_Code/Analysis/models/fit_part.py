"""Fit disjoint cross-validation jobs for the current raw-data run."""
import sys
from pathlib import Path
from rankings import e, study, np, json, specs, plan, preds, N, GroupKFold, StratifiedGroupKFold

def calculate(part, parts):
    src=e.source(study.DATA)
    x,z=[e.read(y,src[y]) for y in (2021,2022)]
    e.prepare(x,z)
    assert all(e.state[y+'_sha256']==h for y,h in json.loads((e.root/'hashes.json').read_text()).items())
    cache=study.CACHE/'folds'
    cache.mkdir(parents=True,exist_ok=True)
    ix=0
    for pop,records in [('all',x),('refit',x[~x.leave])]:
        d=records.sort_index()
        y=d.event.to_numpy(dtype=int)
        for seed in range(N+1):
            for cv in 'GS':
                model=GroupKFold if cv=='G' else StratifiedGroupKFold
                folds=None
                for name,reg in specs.items():
                    if seed and (name,cv) not in [('V10','G'),('T10','S')]:
                        continue
                    ix+=1
                    if (ix-1)%parts!=part:
                        continue
                    if folds is None:
                        folds=list(model(5,shuffle=bool(seed),random_state=seed or None).split(d,y,d.index.to_numpy()))
                    prefix=f'{pop}_{name}_{cv}_{seed}'
                    print(prefix,flush=True)
                    for tag,cols in plan(d).items():
                        assert not (cache/(prefix+tag+'.npy')).exists()
                        preds(d,y,reg+cols,folds,prefix+tag,cache)
if __name__=='__main__':
    calculate(*map(int,sys.argv[1:]))

