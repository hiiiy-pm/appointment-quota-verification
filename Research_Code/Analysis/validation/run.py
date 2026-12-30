"""Targeted UPV policy audit. All row-level data stay in memory."""
from pathlib import Path
import sys,json,hashlib,zipfile,platform,os,time,itertools
import engine as e
from engine import np,pd,require
from sklearn.model_selection import GroupKFold,StratifiedGroupKFold
from policy import rank,assess,bootstrap,metrics
import scipy
root=Path(__file__).resolve().parent
dst=root/'data'
B=2000
ver=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=e.sklearn.__version__,scipy=scipy.__version__)
def digest():
    h=hashlib.sha256()
    for pat in ['*.py','*.csv','hashes.json']:
        for path in sorted(root.glob(pat)):h.update(path.read_bytes())
    h.update(str((ver,B)).encode())
    return h.hexdigest()

def train(d,spec,cv,omit):
    y=d.event.to_numpy(dtype=np.int64);g=d.index.to_numpy()
    folds=list((GroupKFold if cv=='G' else StratifiedGroupKFold)(5).split(d,y,g))
    fields=(e.core if spec[0]=='T' else e.core[2:]+e.flags)+(e.load if spec.endswith('26') else [])
    L=[x for x in d if x.startswith('l_') and not (omit and x.endswith('_coverage'))]
    W=[x for x in d if x.startswith('w_')]
    require(len(L)==(40 if omit else 48) and len(W)==5 and len(fields)==int(spec[1:]),'fields')
    return y,np.stack([e.predict(d[fields+block],y,g,folds) for block in [L,L+W,W]])

def check(key,point,auc):
    pop,spec,cv=key
    issues=[]
    def compare(name,x,y):
        if not np.isclose(x,y,atol=1e-8,rtol=0):
            issues.append(dict(field=name,observed=float(x),expected=float(y)))
    def ref(file):
        df=pd.read_csv(root/file)
        return df[(df['pop']==pop)&(df.spec==spec)&(df.cv==cv)&(df.seed==0)]
    c=ref('commitments.csv').set_index('source')
    a=ref('performance.csv').set_index('source')
    for tag,val in zip(['L','LW','W'],auc):compare(tag+'_auc',val,a.at[tag,'auc'])
    for tag in ['LW','W']:
        r=c.loc[tag]
        for v,w in [('k','seats'),('offers','first'),('M','M'),('L','baseline_cases')]:compare(v,point[v],r[w])
        for mode,raw,protected,lost in [('free','natural_hits','protected_hits','natural_lost'),('equal','matched_hits','both_hits','matched_lost')]:
            prefix=mode+'_'+tag
            compare(prefix+'_unprotected',point.get(prefix+'_unprotected',-1),r[raw])
            compare(prefix+'_protected',point.get(prefix+'_gain',-100000)+point['L'],r[protected])
            compare(prefix+'_lost',point.get(prefix+'_lost',-1),r[lost])
        compare(tag+'_changed',point['free_'+tag+'_changes'],r.protected_changes)
    for r in ref('linked_checks.csv').itertuples():
        mode='free' if r.rule=='as_ranked' else 'equal'
        for col in ('joint','affected'):
            compare(mode+'_'+col,point.get(mode+'_'+col,-1),r.first_joint if col=='joint' else r.first_union)
    return issues

def analyse(y,scores,seed,draws):
    orders=rank(scores)
    grid=[dict(q=q,f=f,**assess(y,orders,q,f)) for q in (5,10,15,20) for f in range(0,min(10,q)+1)]
    point=next(z for z in grid if z['q']==10 and z['f']==5)
    mat=bootstrap(y,orders,draws,seed)
    ci=[]
    for k,col in zip(metrics,mat.T):
        ok=np.isfinite(col)
        lo,hi=np.quantile(col[ok],[0.025,0.975]) if ok.all() else (None,None)
        ci.append(dict(metric=k,estimate=point.get(k),valid=int(ok.sum()),draws=draws,low=lo,high=hi))
    return dict(grid=grid,point=point,intervals=ci,draws=mat[:,0].tolist())

def report(records,token,complete):
    frames={}; diffs=[]
    for label in ['grid','intervals','issues','point']:
        rows=[]
        for rec in records:
            for v in ([rec[label]] if label=='point' else rec[label]):
                rows.append({**rec['design'],**v})
        if rows:frames[label+'.csv']=pd.DataFrame(rows)
    by={tuple(r['design'].values()):r for r in records}
    for (pop,spec,cv,omit),r in by.items():
        if omit or spec.endswith('26'): continue
        other=by.get((pop,spec[0]+'26',cv,False))
        if not other:continue
        diff=np.array(other['draws'])-r['draws']
        lo,hi=np.quantile(diff,[.025,.975])
        diffs.append(dict(pop=pop,family=spec[0],cv=cv,estimate=other['point']['free_LW_gain']-r['point']['free_LW_gain'],low=lo,high=hi))
    if diffs:frames['paired_fields.csv']=pd.DataFrame(diffs)
    status=dict(versions=ver,complete=complete,completed=len(records),total=24,run_id=token,bootstrap=B,
                reference_discrepancies=sum(len(x['issues']) for x in records),purpose='aggregate audit only')
    tmp=root/'Policy_Validation.tmp'
    with zipfile.ZipFile(tmp,'w',compression=8) as z:
        z.writestr('status.json',json.dumps(status,indent=2))
        for name,frame in frames.items():z.writestr(name,frame.to_csv(index=False,encoding='utf-8'))
    tmp.replace(root/'Policy_Validation.zip')

def main():
    require(__debug__ and sys.version_info[:2]==(3,13),'Use standard Python 3.13, without -O')
    require([ver[k] for k in ('numpy','pandas','scipy','sklearn')]==['2.3.5','2.3.3','1.16.3','1.7.2'],'Install requirements.txt')
    dst.mkdir(exist_ok=True)
    if '--download' in sys.argv:
        from fetch import fetch
        fetch(dst)
    inp=e.source(dst)
    print('Checking UPV data...',flush=True)
    a,c=[e.read(y,inp[y]) for y in (2021,2022)]
    hashes=json.loads((root/'hashes.json').read_text())
    require(all(e.state[t+'_sha256']==v for t,v in hashes.items()),'Wrong CSV version; use unedited original files')
    e.prepare(a,c);del c
    require(e.state['leave_match'] and not e.state.get('conflicts') and not e.state['warnings'],'Cohort check failed')
    token=digest();folder=root/'progress'/token;folder.mkdir(parents=True,exist_ok=True)
    jobs=[(p,s,v,False) for p,s,v in itertools.product(['all','refit'],['T10','T26','V10','V26'],['S','G'])]
    jobs.extend([(p,s,v,True) for p,s,v,_ in jobs if s.endswith('10')])
    results=[]
    for idx,(pop,spec,cv,omit) in enumerate(jobs,1):
        tag=dict(pop=pop,spec=spec,cv=cv,omit_coverage=omit)
        file=folder/('%02d.json'%idx)
        print(idx,'/ 24',tag,flush=True)
        if file.exists():
            rec=json.loads(file.read_text());require(rec['design']==tag,'Invalid checkpoint')
        else:
            d=(a if pop=='all' else a[~a.leave]).sort_index()
            y,s=train(d,spec,cv,omit)
            # Same resampling indices for every specification in a population.
            rec=analyse(y,s,91001 if pop=='all' else 91002,B)
            auc=[e.roc_auc_score(y,x) for x in s]
            rec['issues']=[] if omit else check((pop,spec,cv),rec['point'],auc)
            rec['point'].update(dict(zip(['auc_L','auc_LW','auc_W'],map(float,auc))))
            rec['design']=tag
            tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(file)
        results.append(rec)
        report(results,token,idx==24)
    print('Completed. Reference discrepancies:',sum(len(r['issues']) for r in results))
    print('Saved Policy_Validation.zip')
if __name__=='__main__':main()
