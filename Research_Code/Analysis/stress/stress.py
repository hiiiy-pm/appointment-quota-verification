"""Hold the issued register fixed, then vary evidence and fold assignment."""
import engine as e
from engine import np,pd,require
from sklearn.model_selection import StratifiedGroupKFold,GroupKFold
from policy import assess,rank
from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent

def audit(d,pop,cv,repeats):
    d=d.sort_index()
    y=d.event.to_numpy(dtype=int)
    g=d.index.to_numpy()
    require(d.index.is_unique,'IDs')
    l=[c for c in d if c.startswith('l_')]
    m=[c for c in l if not c.endswith('_coverage')]
    w=[c for c in d if c.startswith('w_')]
    require((len(l),len(m),len(w))==(48,40,5),'features')
    def fit(seed):
        split=(StratifiedGroupKFold if cv=='S' else GroupKFold)(5,shuffle=bool(seed),random_state=seed or None)
        folds=list(split.split(d,y,g))
        return lambda cols:e.predict(d[cols],y,g,folds)
    base=fit(0)
    a=base(e.core+l)
    reference=pd.read_csv(here/'point.csv')
    ref=reference[(reference['pop']==pop)&(reference.spec=='T10')&(reference.cv==cv)&(~reference.omit_coverage)].iloc[0]
    def row(name,seed,x,b,c):
        orders=rank([x,b,c])
        r=assess(y,orders)
        if name=='reference':
            require(all(r[k]==ref[k] for k in r),'reference mismatch')
        H=set(rank([a])[0,:r['offers']])
        return dict(pop=pop,cv=cv,scenario=name,seed=seed,reference_bookings_replaced=len(H-set(orders[0,:r['offers']])),**r)
    yield row('reference',0,a,base(e.core+l+w),base(e.core+w))
    yield row('T26_fixed',0,a,base(e.core+e.load+l+w),base(e.core+e.load+w))
    for name,reg in [('no_coverage',e.core),('monthly_only',[])]:
        x,b,c=[base(reg+cols) for cols in (m,m+w,w)]
        yield row(name+'_fixed',0,a,b,c)
        yield row(name+'_rebuilt',0,x,b,c)
    for seed in range(1,repeats+1):
        f=fit(seed)
        b=f(e.core+l)
        yield row('L_refits_only',seed,a,b,fit(100+seed)(e.core+l))
        yield row('updates_refit_fixed',seed,a,f(e.core+l+w),f(e.core+w))
        print(pop,cv,seed,flush=True)

if __name__=='__main__':
    require(sys.version_info[:2]==(3,13) and [np.__version__,pd.__version__,e.sklearn.__version__]==['2.3.5','2.3.3','1.7.2'],'Install the specified dependencies')
    src=e.source(Path(sys.argv[1]))
    a,c=[e.read(i,src[i]) for i in (2021,2022)]
    require(all(e.state[t+'_sha256']==v for t,v in json.loads((here/'hashes.json').read_text()).items()),'input')
    e.prepare(a,c)
    require(e.state['leave_match'] and not e.state.get('conflicts') and not e.state['warnings'],'cohort')
    jobs=['all_S','all_G','refit_S','refit_G']
    part=sys.argv[2] if len(sys.argv)>2 else None
    require(part is None or part in jobs,'population and fold')
    rows=[]
    for pop,d in [('all',a),('refit',a[~a.leave])]:
        for cv in ['S','G']:
            if part and part!=pop+"_"+cv:continue
            rows.extend(audit(d,pop,cv,10))
    require(len(rows)==(26 if part else 104),'incomplete')
    pd.DataFrame(rows).to_csv(here/('stress_'+part+'.csv' if part else 'stress_results.csv'),index=False)
    print(len(rows),'aggregate rows')
