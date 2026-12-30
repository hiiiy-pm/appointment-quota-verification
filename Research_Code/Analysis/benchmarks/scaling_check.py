"""Check timed values with explicit extremal registers for every local swap budget."""
import numpy as np
from pathlib import Path
import pandas as pd
from scale import case

def front(row,k,up):
    old=[i for i,t in enumerate(row) if t=='H']
    new=[i for i,t in enumerate(row) if t=='O']
    fixed={i for i,t in enumerate(row) if t=='C'}
    initial=fixed|set(old)
    if up:old.reverse()
    else:new.reverse()
    held=initial.copy()
    def fill():
        free=[i for i in range(len(row)) if i not in held]
        return sum(row[i]=='N' for i in free[:k-len(held)])
    counts=[fill()]
    for i,j in zip(old,new):
        held.remove(i)
        held.add(j)
        counts.append(fill())
    return counts

def verify(pools,target):
    lower=upper=np.array([0],dtype=int)
    for s,k in pools:
        def extend(arr,up):
            z=np.add.outer(arr,front(s,k,up))
            ij=np.add.outer(np.arange(z.shape[0]),np.arange(z.shape[1]))
            out=np.full(sum(z.shape)-1,-1 if up else 10**9)
            (np.maximum if up else np.minimum).at(out,ij.ravel(),z.ravel())
            return out
        lower,upper=extend(lower,False),extend(upper,True)
    return int(np.where((lower<=target)&(upper>=target))[0][0])

def check(f):
    df=pd.read_csv(f,float_precision='round_trip')
    assert len(df)==90
    records=[]
    for key,d in df.groupby(['p','n','seed']):
        assert set(d.method)=={'IP','DP'} and len(d)==2
        pools,e,q=case(*map(int,key))
        assert all(d.start==e) and all(d.target==q)
        value=verify(pools,q)
        x,y=[d[d.method==m].iloc[0] for m in ['DP','IP']]
        assert value==x.cost
        if y.status=='optimal':assert y.cost==value and abs(y.absolute_gap)<1e-5
        elif y.status=='limit':assert pd.isna(y.cost) or y.cost>=value
        else:raise ValueError(y.status)
        records.append([*key,e,q,value,y.status,y.cost,y.cost-value])
    return pd.DataFrame(records,columns='p n seed start target optimum status incumbent excess'.split())
if __name__=='__main__':
    import sys
    f=Path(sys.argv[1]) if len(sys.argv)>1 else Path('performance/scale.csv')
    check(f).to_csv(Path('output/scale_check.csv') if len(sys.argv)==1 else f.with_name('scale_check.csv'),index=False)

