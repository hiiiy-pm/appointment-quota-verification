"""Out-of-year replay. No primary test outcomes are inferred."""
from verify import e, inputs, report, root, np, pd, Path, choose, json, zipfile, sys,  hashlib, traceback
from external import run
import transfer as t
from turnover import reserve

def check(v,name):
    if not v: raise ValueError(name)

def compare(rows,ref,keys):
    a=pd.DataFrame(rows).set_index(keys,verify_integrity=True).sort_index()
    b=pd.read_csv(root/'ref'/(ref+'.csv')).set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(a[b.columns],b,check_dtype=False,rtol=0,atol=1e-8)

def scenarios(P,label,y=None):
    n=len(P[0]);k=(n+9)//10;f=(n+19)//20
    check(all(len(p)==n and np.isfinite(p).all() for p in P),'scores')
    L,A,B=[choose(p,k) for p in P]
    first=choose(P[0],f)
    check(np.all(~first|L),'first')
    m=min(int((q&~L).sum()) for q in (A,B))
    rows=[]
    original=m
    for rule in (['ranked','equal','feasible_cap'] if m>k-f else ['ranked','equal']):
        m=min(original,k-f) if rule=='feasible_cap' else original
        matched=rule!='ranked'
        feasible=not matched or m<=k-f
        a,b=[choose(p,k,L,m) for p in P[1:]] if matched else (A,B)
        x=dict(design=label,rule=rule,original_M=original,open_slots=k-f,shortfall=max(0,original-(k-f)),feasible=feasible,n=n,seats=k,offers=f,affected=int((L&~(a&b)).sum()),
            joint=int((L&~(a|b)).sum()),offer_union=int((first&~(a&b)).sum()),offer_joint=int((first&~(a|b)).sum()))
        if y is not None:
            x['base_cases']=int(y[L].sum())
            x['both_cases']=int(y[L&~(a|b)].sum())
            x['one_cases']=int(y[L&(a^b)].sum())
        for name,p,q in [('add',P[1],a),('sub',P[2],b)]:
            x[name+'_lost']=int((first&~q).sum())
            if not feasible:continue
            z=reserve(p,k,first,L,m) if matched else reserve(p,k,first)
            lost=first&~q
            check(z.sum()==k and np.all(z[first]) and np.array_equal(z&~q,lost),'restore')
            change=int((z&~L).sum())
            if matched:check(change==m and np.array_equal(z&~L,q&~L),'equal')
            x[name+'_lost']=int(lost.sum());x[name+'_changes']=change
            if y is not None:
                gain=int(y[z].sum())-x['base_cases']
                check(abs(gain)<=change,'gain')
                x[name+'_gain']=gain
                x[name+'_protection_delta']=int(y[z].sum())-int(y[q].sum())
        check(x['offer_union']+x['offer_joint']==x['add_lost']+x['sub_lost'],'union')
        rows.append(x)
    return rows

def uk(path):
    groups=[]
    def record(p,y):
        groups.append(scenarios(p,'UK',y))
        return report(p,y)
    raw=run(path,record)
    compare(raw,'external',['term'])
    rows=[];old=[]
    for z,g in zip(raw,groups):
        for x in g:
            x['term']=z['term'];rows.append(x)
            if x['rule']=='feasible_cap':continue
            u=x['both_cases'];U=x['joint'];s=x['one_cases'];S=x['affected']-U
            old.append(dict(term=z['term'],rule='as_ranked' if x['rule']=='ranked' else 'matched_100',U=U,u=u,S=S,s=s,gap_pp=100*(u/U-s/S)))
    compare(old,'OULAD',['term','rule'])
    check(len(rows)==6,'uk_count')
    return rows

def spain(path):
    a,c=inputs(path);src=e.source(path);mask=~c.index.isin(a.index)
    d=c.loc[mask].copy()
    check(len(d)==6803 and d.index.is_monotonic_increasing,'new')
    for col in e.flags:
        check(a[col].dropna().eq(0).all(),'flag')
        d[col]=np.where(d[col].notna(),0.,np.nan)
    rows=[];later=[];stats=[];members=[]
    for annual in (False,True):
        target=t.labels(src[2021],a,1364) if annual else a.event.to_numpy()
        y=t.labels(src[2022],c,1494)[mask] if annual else None
        for spec in t.r.specs:
            print('annual_A' if annual else 'membership',spec,flush=True)
            scores={}
            for name in ['L','LW','W']:
                cols=t.cols(a,spec,name)
                scores[name]=t.fit(a[cols],target,d[cols])
            P=list(scores.values())
            if annual:
                stats.extend(t.evaluate(y,scores,spec)[0])
                members.extend(t.allocation(y,scores,spec,'annual_A'))
            else:later.append(dict(spec=spec,**report(P)))
            for row in scenarios(P,'annual_A' if annual else 'membership_only',y):
                row['spec']=spec;rows.append(row)
    compare(later,'later',['spec'])
    compare(stats,'annual_A_metrics',['spec','source'])
    compare(members,'annual_A_membership',['spec','rule'])
    check(len(rows)==16,'count')
    return rows

def selftest():
    rng=np.random.default_rng(20261222)
    for n in (200,681,6803):
        L=rng.random(n);P=[L,L+rng.random(n)*.025,L+rng.random(n)*.035]
        y=rng.integers(0,2,n)
        for i,j in zip(scenarios(P,'demo',y),scenarios(P,'demo')):
            check('base_cases' not in j and all(i[k]==v for k,v in j.items()),'no_outcome')
    for n,budget,gap in [(3432,182,10),(6798,353,13)]:
        a=np.arange(n,0,-1); b=np.roll(a,budget); w=np.roll(a,budget+20)
        u,v,z=scenarios([a,b,w],'demo',np.arange(n)%2)
        check(v['shortfall']==gap and not v['feasible'] and 'add_gain' not in v and z['feasible'] and z['add_changes']==budget-gap,'cap')
    print('Replay tests passed.')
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
            payload[name+'.csv']=pd.DataFrame(rows).to_csv(index=False,na_rep='NA')
            status['steps'][name]=dict(matched=True,rows=len(rows))
        except Exception as err:
            traceback.print_exc()
            status['steps'][name]=dict(matched=False,error=type(err).__name__,line=traceback.extract_tb(err.__traceback__)[-1].lineno)
    status['success']=len(payload)==2
    name='Cohort_Replay.zip'
    with zipfile.ZipFile(root/name,'x',8) as z:
        z.writestr('status.json',json.dumps(status,indent=2))
        for f,s in payload.items():z.writestr(f,s)
    print(name,status['steps'])
    return int(not status['success'])
if __name__=='__main__':sys.exit(main())
