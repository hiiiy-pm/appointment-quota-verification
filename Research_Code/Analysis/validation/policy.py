"""Paired, fixed-score bootstrap. Inputs already sorted by ascending pseudonym."""
import numpy as np

def rank(scores):
    return np.argsort(-np.asarray(scores),axis=1,kind="stable")

def copy_order(order,counts):
    # Every copy receives its own distinct index in ascending student/copy order.
    # Map the sorted, expanded sequence back to those indices, including cutoff ties.
    n=len(counts)
    pos=counts.cumsum()-counts
    out=[]
    for o in order:
        w=counts[o]
        out.append(np.arange(n)+np.repeat(pos[o]-(w.cumsum()-w),w))
    return np.array(out)

def assess(y,orders,q=10,f=5):
    n=len(y)
    k=(q*n+99)//100
    F=(f*n+99)//100
    if not (0<=F<=k<=n): raise ValueError('capacity')
    b=np.zeros(n,bool); b[orders[0,:k]]=True
    h=np.zeros(n,bool); h[orders[0,:F]]=True
    M=min(int((~b[o[:k]]).sum()) for o in orders[1:])
    base=int(y[b].sum())
    vals=dict(k=k,offers=F,L=base,M=M,margin=k-F-M)
    for mode in ['free','equal']:
        if mode=='equal' and M>k-F:continue
        lost=[]
        for label,o in zip(['LW','W'],orders[1:]):
            if mode=='free':
                raw=o[:k]
                rest=o[~h[o]][:k-F]
            else:
                outsiders=o[~b[o]][:M]
                raw=np.r_[o[b[o]][:k-M],outsiders]
                rest=np.r_[o[(b&~h)[o]][:k-F-M],outsiders]
            removed=h.copy();removed[raw]=False;lost.append(removed)
            v=mode+'_'+label
            vals[v+'_unprotected']=int(y[raw].sum())
            vals[v+'_gain']=int(y[h].sum()+y[rest].sum())-base
            vals[v+'_changes']=int((~b[rest]).sum())
            vals[v+'_lost']=int(removed.sum())
        vals[mode+'_joint']=int((lost[0]&lost[1]).sum())
        vals[mode+'_affected']=int((lost[0]|lost[1]).sum())
        vals[mode+'_LW_minus_W']=vals[mode+'_LW_gain']-vals[mode+'_W_gain']
        vals[mode+'_changes_LW_minus_W']=vals[mode+'_LW_changes']-vals[mode+'_W_changes']
    return vals

metrics=['free_LW_gain','free_W_gain','free_LW_minus_W','free_changes_LW_minus_W','free_joint','free_affected','equal_LW_gain','equal_W_gain','equal_LW_minus_W','equal_joint','equal_affected']
def bootstrap(y,orders,B,seed):
    rng=np.random.default_rng(seed);n=len(y)
    mat=np.empty((B,len(metrics)))
    for i in range(B):
        counts=np.bincount(rng.integers(n,size=n),minlength=n)
        row=assess(np.repeat(y,counts),copy_order(orders,counts))
        mat[i]=[row.get(k,np.nan) for k in metrics]
        if (i+1)%500==0:print('  bootstrap',i+1,'/',B,flush=True)
    return mat
