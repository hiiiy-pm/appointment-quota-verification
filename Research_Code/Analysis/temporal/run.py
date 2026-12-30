"""Historical, two-decision OULAD replay. Only aggregate data leave the process."""
from pathlib import Path
from contextlib import contextmanager
import sys,zipfile,json,platform
import numpy as np,pandas as pd,sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
K=['code_module','code_presentation','id_student']
def check(ok,msg):
    if not ok: raise ValueError(msg)

@contextmanager
def source(path,name):
    files=[path] if path.is_file() else list(path.rglob('*'))
    need=name.lower()+'.csv'
    raw=[p for p in files if p.name.lower()==need and '__MACOSX' not in p.parts]
    if raw:
        check(len(raw)==1,'Duplicate '+need)
        with raw[0].open('rb') as h: yield h
        return
    found=[]
    for p in files:
        if p.suffix.lower()=='.zip':
            with zipfile.ZipFile(p) as z:
                found.extend((p,f) for f in z.namelist() if Path(f).name.lower()==need and '__MACOSX' not in f)
    check(len(found)==1,'Extract the archive once and supply one copy of '+need)
    p,f=found[0]
    with zipfile.ZipFile(p) as z,z.open(f) as h:yield h

def load(path):
    with source(path,'studentRegistration') as h:
        reg=pd.read_csv(h,usecols=K+['date_registration','date_unregistration'],na_values=['?'])
    for c in reg.columns:
        if c.startswith('date_'):
            reg[c]=pd.to_numeric(reg[c],errors='raise')
            check(reg[c].dropna().mod(1).eq(0).all(),'Noninteger date')
    check(not reg.duplicated(K).any() and not reg[K].isna().any().any(),'Registration keys')
    groups=[]
    with source(path,'studentVle') as h:
        for x in pd.read_csv(h,usecols=K+['date','sum_click'],chunksize=350000):
            check(x.notna().all().all() and x.sum_click.ge(0).all(),'Invalid activity')
            groups.append(x[x.date.between(0,41)].groupby(K+['date']).sum_click.sum())
    daily=pd.concat(groups).groupby(level=list(range(4))).sum().reset_index()
    return reg,daily

def snapshot(reg,daily,term,cut,allowed,exclude):
    x=reg[(reg.code_presentation==term)&(reg.date_registration<=cut)&
          (reg.date_unregistration.isna()|(reg.date_unregistration>cut))&
          ~reg.id_student.isin(exclude)].copy()
    if allowed is not None:x=x[x.code_module.isin(allowed)]
    x=x.sort_values(['id_student','code_module']).drop_duplicates('id_student')
    x=x[K+['date_registration']]
    a=daily[(daily.code_presentation==term)&daily.date.between(0,cut)&(daily.sum_click>0)].copy()
    a=a.merge(x,on=K,validate='many_to_one')
    a=a[a.date>=a.date_registration].copy()
    a['recent']=a.sum_click.where(a.date>cut-7,0)
    counts=a.groupby(K).agg(clicks=('sum_click','sum'),days=('date','size'),recent=('recent','sum'),last=('date','max'))
    b=x.join(counts,on=K).set_index('id_student')
    b['gap']=cut-b['last'].fillna(-1)
    return b.drop(columns='last').fillna(0)

def outcome(reg,frame,cut):
    dates=reg.set_index(K).date_unregistration.reindex(pd.MultiIndex.from_frame(frame.reset_index()[K]))
    check((dates.isna()|(dates>cut)).all(),'Pre-landmark outcome')
    return pd.Series(dates.between(cut+1,120).astype(int).to_numpy(),index=frame.index)

def features(d,mods):
    x=d[['date_registration','clicks','days','recent','gap']].copy()
    for m in mods:x['module_'+m]=(d.code_module==m).astype(int)
    return x

def rank(train,test,reg,cut,mods):
    y=outcome(reg,train,cut)
    check(y.nunique()==2 and len(test)>0,'Insufficient training or test records')
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,solver='lbfgs'))
    model.fit(features(train,mods),y)
    s=pd.Series(model.predict_proba(features(test,mods))[:,1],index=test.index)
    # Preassigned random key, independent of labels. Recomputed in sorted ID order.
    z=pd.DataFrame({'score':s,'tie':np.random.default_rng(2600+cut).permutation(len(s))})
    return z.sort_values(['score','tie'],ascending=[False,True]).score,int(y.sum())

def allocate(L,order,H,k,M):
    orig=set(L)
    check(len(order)==len(set(order)) and H<=orig<=set(order) and len(H)<=k<=len(order),'Pool')
    free=H|set([i for i in order if i not in H][:k-len(H)])
    new=[i for i in order if i not in orig]
    old=[i for i in order if i in orig-H]
    lo=max(0,k-len(orig));hi=min(k-len(H),len(new))
    fixed=None
    if lo<=M<=hi:
        fixed=H|set(new[:M])|set(old[:k-len(H)-M])
        check(len(fixed)==k and len(fixed-free)==abs(M-len(free-orig)),'Allocation identity')
    return free,fixed,lo,hi

def run(reg,daily,term):
    old='2013'+term;new='2014'+term
    exclude=set(reg.loc[reg.code_presentation==old,'id_student'])
    a=snapshot(reg,daily,old,20,None,set())
    mods=sorted(a.code_module.unique())
    b=snapshot(reg,daily,new,20,mods,exclude)
    check(set(b.index).isdisjoint(exclude),'Identity overlap')
    def carry(x):
        # Students remain on their day-20 module.
        sub=reg.merge(x.reset_index()[K],on=K,validate='one_to_one')
        return snapshot(sub,daily,x.code_presentation.iloc[0],41,mods,set())
    c,d=carry(a),carry(b)
    s,u=rank(a,b,reg,20,mods)
    k=(len(b)+9)//10;M=(k+2)//5
    L=list(s.index[:k])
    t,v=rank(c,d,reg,41,mods)
    alive=[i for i in L if i in d.index];order=list(t.index)
    check(len(d)>=k and len(b)>=100,'Test pool too small')
    lists=[]
    for pct in (0,25,50,75,100):
        initial=set(L[:(k*pct+99)//100])
        H=initial&set(alive)
        free,fixed,lo,hi=allocate(alive,order,H,k,M)
        e=len(free-set(alive))
        row=dict(term=term,booking_pct_of_k=pct,k=k,M=M,initial=len(initial),released=len(initial-H),
          protected=len(H),original_exits=k-len(alive),minimum=lo,maximum=hi,feasible=fixed is not None,
          flexible_entrants=e,shift=M-e if fixed is not None else None,
          missing_before_protection=len(H-set(order[:k])))
        lists.append((row,free,fixed))
    # The alternative sequence starts with the surviving 50% register
    # and prioritises originals already selected without using future outcomes.
    anchor,Hfree,_=lists[2]
    start=set(L[:anchor['initial']])&set(alive)
    seq=[i for i in alive if i in Hfree-start]+[i for i in alive if i not in Hfree]
    for row,free,fixed in lists:
        delta=row['protected']-len(start)
        if row['booking_pct_of_k']<50:continue
        alt=start|set(seq[:delta])
        comp,_,_,_=allocate(alive,order,alt,k,M)
        top=len(comp-set(alive))
        check(len(alt)==row['protected'] and top==min(anchor['flexible_entrants'],k-len(alt))
              and top>=row['flexible_entrants'],'Continuation')
        row['upper_from_half']=top
        row['constructed_shift']=M-top if fixed is not None else None
    # Test outcomes are constructed only after every list for this term is frozen.
    y,z=outcome(reg,b,20),outcome(reg,d,41)
    perf=[]
    for cut,train,events,score,label in [(20,a,u,s,y),(41,c,v,t,z)]:
        perf.append(dict(term=term,day=cut,train=len(train),train_events=events,test=len(score),
            test_events=int(label.sum()),overlap=len(set(train.index)&set(score.index)),
            boundary_ties=int((score==score.iloc[k-1]).sum()),auc=roc_auc_score(label.loc[score.index],score) if label.nunique()==2 else None))
    rows=[]
    for r,free,fixed in lists:
        r['flexible_events']=int(z.loc[list(free)].sum())
        r['fixed_events']=int(z.loc[list(fixed)].sum()) if fixed is not None else None
        rows.append(r)
    return perf,rows

def main(path):
    reg,act=load(path)
    perf=[];rows=[]
    for term in 'BJ':
        p,r=run(reg,act,term);perf+=p;rows+=r
    status=dict(complete=True,python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,
                sklearn=sklearn.__version__,missing_registration=int(reg.date_registration.isna().sum()),
                horizon=120,landmarks=[20,41],design='two_cutoffs')
    with zipfile.ZipFile('Temporal.zip','x',compression=8) as out:
        for name,data in [('performance',perf),('allocations',rows)]:
            out.writestr(name+'.csv',pd.DataFrame(data).to_csv(index=False,na_rep='NA'))
        out.writestr('status.json',json.dumps(status,indent=2))
    print('Completed: Temporal.zip')
if __name__=='__main__':main(Path(sys.argv[1] if len(sys.argv)>1 else 'data'))
