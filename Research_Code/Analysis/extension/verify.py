"""Local tests with aggregate-only output. No private caches."""
import engine as e
import transfer as t
from engine import np,pd,root,require,io,sys,json,zipfile,hashlib,Path
from turnover import choose
import traceback,math
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
def report(P,y=None):
    n=len(P[0]); k=(n+9)//10
    l,x,w=[choose(p,k) for p in P]
    out=dict(n=n,k=k)
    if y is not None:
        out['events']=int(y.sum())
        for tag,b,p in zip(['L','plus','sub'],[l,x,w],P):
            out[tag+'_hits']=int(y[b].sum())
            out[tag+'_auc']=roc_auc_score(y,p)
            out[tag+'_boundary_ties']=int((p==p[b].min()).sum())
    for rule in ['ranked','equal']:
        a,b=[int((z&~l).sum()) for z in [x,w]]
        if rule=='equal':
            a=b=min(a,b)
            x,w=[choose(p,k,l,a) for p in P[1:]]
        d=int((l&~(x&w)).sum());u=int((l&~(x|w)).sum());r=int((x&~w).sum())
        assert d==a+b-u and 2*r+u==int(((x^w)|(l&~(x|w))).sum())
        stats=dict(a=a,b=b,at_risk=d,both_omit=u,combined=2*r+u,disagreements=2*r)
        if y is not None:stats.update(enter_plus=int(y[x&~l].sum()),enter_sub=int(y[w&~l].sum()))
        out.update({rule+'_'+q:v for q,v in stats.items()})
    return out
def inputs(path):
    require(hasattr(math,'fma'),'python_313_required')
    src=e.source(path)
    a,c=[e.read(y,src[y]) for y in (2021,2022)]
    require(all(e.state[y+'_sha256']==v for y,v in json.loads((root/'hashes.json').read_text()).items()),'hash')
    e.prepare(a,c)
    require(e.state['leave_match'] and not e.state.get('conflicts') and not e.state['2021_missing'] and not e.state['2022_missing'],'counts')
    return a,c
def future(a,c):
    # The 2021 target uses absence from the 2022 file. This is retrospective only.
    d=c[~c.index.isin(a.index)].copy()
    require(len(d)==6803 and d.index.is_monotonic_increasing and not d.index.isin(a.index).any(),'overlap')
    for k in e.flags:
        require(a[k].dropna().eq(0).all(),'flag')
        d[k]=np.where(d[k].notna(),0.,np.nan)
    rows=[]
    for s in t.r.specs:
        print('Membership only',s)
        P=[]
        for tag in ['L','LW','W']:
            cols=t.cols(a,s,tag)
            P.append(t.fit(a[cols],a.event.to_numpy(),d[cols]))
        rows.append(dict(spec=s,**report(P)))
    return rows
def filterfit(X,y,fs):
    p=np.full(len(y),np.nan)
    for i,j in fs:
        use=[k for k in X if X[k].iloc[i].nunique(dropna=True)>1]
        tr=X.iloc[i][use];te=X.iloc[j][use]
        p[j]=t.fit(tr,y[i],te)
    require(np.isfinite(p).all(),'pred')
    return p
def probe(a):
    ix=['pop','spec','source']
    def ref(n):return pd.read_csv(root/'ref'/(n+'.csv'))
    old=ref('prior').set_index(ix)
    perf=ref('performance').query("cv=='G' and seed==0").set_index(ix)
    lists=ref('lists').query("cv=='G' and seed==0 and q==10").set_index(ix)
    v=ref('p11_registration_variables').set_index('baseline')
    rows=[]
    for pop,d in [('all',a),('refit',a[~a.leave])]:
        y=d.event.to_numpy();g=d.index.to_numpy();fs=list(GroupKFold(5).split(d,y,g))
        for s in ['V10','V26']:
            reg=v.loc['full' if s=='V26' else 'conservative','variables'].replace('n_courses','courses').split(';')
            require(sorted(reg)==sorted(t.r.specs[s]),'fields')
            for order in [0,1]:
                for drop in [0,1]:
                    print('Audit',pop,s,order,drop,flush=True)
                    P=[]; group=[]
                    for tag in ['L','LW','W']:
                        k=pop,s,tag
                        cols=(reg+t.r.plan(d)[tag]) if order else t.cols(d,s,tag)
                        require(sorted(cols)==sorted(t.cols(d,s,tag)),'whitelist')
                        X=d[cols]
                        p=filterfit(X,y,fs) if drop else e.predict(X,y,g,fs)
                        P.append(p);auc=roc_auc_score(y,p);hits=int(y[choose(p,(len(d)+9)//10)].sum())
                        group.append(dict(pop=pop,spec=s,old_order=order,drop_constant=drop,source=tag,
                           auc=auc,hits=hits,prior_auc_gap=auc-old.loc[k,'auc'],prior_hits_gap=hits-old.loc[k,'hits'],
                           current_auc_gap=auc-perf.loc[k,'auc'],current_hits_gap=hits-lists.loc[k,'hits']))
                    q=report(P)
                    rows.extend([dict(**x,**q) for x in group])
    return pd.DataFrame(rows)
def main():
    from external import run
    results={};status=dict(steps={},warnings=[],python=sys.version.split()[0],sklearn=e.sklearn.__version__,pandas=pd.__version__,numpy=np.__version__)
    status['hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in list(root.glob('*.py'))+list((root/'ref').glob('*.csv'))}
    def get(i,title,default):
        val=(sys.argv[i] if len(sys.argv)>i else input(title)).strip().strip('"')
        return None if val=='-' else Path(val or default)
    u=get(1,r'UPV directory [./data], - skips: ',root/'data')
    o=get(2,'OULAD directory or ZIP, - skips [./OULAD]: ',root/'OULAD')
    def step(name,func):
        try:
            obj=func()
            if name!='input':
                df=pd.DataFrame(obj)
                require(len(df)==dict(external=2,history=48,later=4)[name] and not df.isna().any().any(),'incomplete')
                results[name+'.csv']=df.to_csv(index=False)
                if name=='history':
                    sub=df.query('old_order==0 and drop_constant==0')
                    status['current_matches']=int(((sub.current_auc_gap.abs()<=1e-8)&(sub.current_hits_gap==0)).sum())
                    if status['current_matches']!=12:status['warnings'].append('current_reference_drift')
            status['steps'][name]='done'
            return obj
        except Exception as ex:
            status['steps'][name]=dict(error=type(ex).__name__,lines=[x.lineno for x in traceback.extract_tb(ex.__traceback__) if Path(x.filename).parent==root])
            print(name,'failed',status['steps'][name])
    if o is not None:step('external',lambda:run(o,report))
    if u is not None:
        pair=step('input',lambda:inputs(u))
        if pair is not None:
            a,c=pair
            step('later',lambda:future(a,c))
            step('history',lambda:probe(a))
    status['success']=bool(results) and all(v=='done' for v in status['steps'].values())
    status['all_modules']=len(results)==3
    f=root/'External_Analysis.zip'
    with zipfile.ZipFile(f,'x',8) as z:
        z.writestr('status.json',json.dumps(status,indent=2))
        for k,v in results.items():z.writestr(k,v)
    print(f.name,status['steps'],status['warnings'])
if __name__=='__main__':main()
