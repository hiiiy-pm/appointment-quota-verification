"""Aggregate cross-tabs for the two partially identified quantities in Section E.1."""
from verify import e, inputs, report, root, np, pd, Path, choose, roc_auc_score, json, zipfile, sys,  hashlib, traceback
from external import run
from turnover import DESIGNS,r

def check(ok,label):
    if not ok: raise ValueError(label)

def read(name):
    return pd.read_csv(root/'ref'/(name+'.csv'))

def cross(P,y):
    n=len(y); k=(n+9)//10
    l,x,w=[choose(p,k) for p in P]
    first=choose(P[0],(n+19)//20)
    m=min(int((q&~l).sum()) for q in (x,w))
    rows=[]
    for rule in ('as_ranked','matched_100'):
        if rule=='matched_100':
            x,w=[choose(p,k,l,m) for p in P[1:]]
        both=l&~(x|w); one=l&(x^w)
        U,S=int(both.sum()),int(one.sum())
        u,s=int(y[both].sum()),int(y[one].sum())
        check(U*S>0 and U+S==int((l&~(x&w)).sum()),'denominator')
        check(2*u+s==int(y[l&~x].sum()+y[l&~w].sum()),'cases')
        rows.append(dict(rule=rule,U=U,u=u,S=S,s=s,gap_pp=100*(u/U-s/S),
            first_LW=int((first&~x).sum()),first_W=int((first&~w).sum()),
            first_joint=int((first&both).sum()),first_union=int((first&(one|both)).sum())))
    return rows

def uk(path):
    blocks=[]
    def observer(P,y):
        blocks.append(cross(P,y))
        return report(P,y)
    raw=run(path,observer)
    pd.testing.assert_frame_equal(pd.DataFrame(raw),read('external'),check_dtype=False,rtol=0,atol=1e-8)
    out=[]
    for z,block in zip(raw,blocks):
        q=read('external_identification').set_index('term').loc[z['term']]
        check(q.minimum<=block[0]['u']<=q.maximum,'UK_bounds')
        for h in block:
            out.append(dict(term=z['term'],**{a:v for a,v in h.items() if not a.startswith('first_')}))
    check(len(out)==4,'terms')
    return out

def spain(path):
    a,_=inputs(path)
    ix=['pop','spec','cv','seed']
    perf=read('performance').set_index(ix+['source'])
    lists=read('lists').query('q==10').set_index(ix+['source'])
    prior=read('review_outcomes').set_index(ix+['rule'])
    offers=read('commitments').set_index(ix+['source'])
    out=[]
    for pop,spec,cv in DESIGNS:
        key=(pop,spec,cv,0); print('UPV',*key,flush=True)
        d=(a if pop=='all' else a[~a.leave]).sort_index()
        g=d.index.to_numpy(); y=d.event.to_numpy(dtype=np.int64)
        folds=list((r.GroupKFold if cv=='G' else r.StratifiedGroupKFold)(5).split(d,y,g))
        P=[]
        for tag in ('L','LW','W'):
            p=e.predict(d[r.specs[spec]+r.plan(d)[tag]],y,g,folds=folds)
            i=key+(tag,)
            check(abs(roc_auc_score(y,p)-perf.loc[i,'auc'])<=1e-8,'AUC')
            check(int(y[choose(p,(len(d)+9)//10)].sum())==lists.loc[i,'hits'],'hits')
            P.append(p)
        for h in cross(P,y):
            ref=prior.loc[key+(h['rule'],)]
            check(all(h[t]==ref[t] for t in ('U','u','S','s')),'partition')
            if h['rule']=='matched_100':
                for tag in ('LW','W'):
                    check(h['first_'+tag]==offers.loc[key+(tag,),'matched_lost'],'offers')
                for t in ('first_joint','first_union'):
                    check(ref[t+'_min']<=h[t]<=ref[t+'_max'],'bounds')
            out.append(dict(pop=pop,spec=spec,cv=cv,**h))
    check(len(out)==32,'designs')
    return out

def selftest():
    p=np.arange(100,0,-1,dtype=float)
    x=p.copy();w=p.copy()
    x[[0,6,7]]=0;w[[0,7,8]]=0
    y=(np.arange(100)%2==0).astype(int)
    for q in cross([p,x,w],y):
        check([q[t] for t in ('U','u','S','s','first_joint','first_union')]==[2,1,2,2,1,1],'synthetic')
    print('Cross-tab self-test passed.')

def main():
    selftest()
    if '--test' in sys.argv:return
    def resolve(i,default):
        return Path(sys.argv[i]) if len(sys.argv)>i else (root/default if (root/default).exists() else Path(defaults[i-1]))
    defaults=[root/"data",root/"OULAD"]
    status=dict(python=e.state['python'],sklearn=e.state['sklearn'],pandas=pd.__version__,numpy=np.__version__,steps={})
    status['hashes']={str(p.relative_to(root).as_posix()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*root.glob('*.py'),*root.glob('ref/*.csv'),root/'hashes.json']}
    payload={}
    for name,fn,i,folder in [('OULAD',uk,2,'OULAD'),('UPV',spain,1,'data')]:
        try:
            print(name,flush=True)
            rows=fn(resolve(i,folder))
            payload[name+'.csv']=pd.DataFrame(rows).to_csv(index=False)
            status['steps'][name]=dict(matched=True,rows=len(rows))
        except Exception as err:
            traceback.print_exc()
            status['steps'][name]=dict(matched=False,error=type(err).__name__,line=traceback.extract_tb(err.__traceback__)[-1].lineno)
    status['success']=len(payload)==2
    name='Cross_Tabulations.zip'
    with zipfile.ZipFile(root/name,'x',8) as z:
        z.writestr('status.json',json.dumps(status,indent=2))
        for f,s in payload.items():z.writestr(f,s)
    print(name,status['steps'])
    return int(not status['success'])
if __name__=='__main__':sys.exit(main())
