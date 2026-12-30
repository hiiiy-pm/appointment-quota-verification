"""Compare time distributions, solver status, elapsed deadlines and solution quality."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from decision_tables import emit
from scale import case
from scaling_check import check
from repeat_trials import interval

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'performance'
OUT = ROOT/'output'
TASKS = [(4,'near'),(4,'one'),(16,'one'),(32,'one'),(10000,'1')]
INDEX = ['p','n','seed','start','target']


def read(folder,name):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def rankings(folders,dest):
    rows = []
    parts = []
    for label, folder in folders:
        single, pool = read(folder,'sessions'), read(folder,'batch_timings')
        ids = single.iloc[:,:4], pool.iloc[:,:-2]
        if label == 'Linux':
            reference = ids
        assert all(u.equals(v) for u,v in zip(ids,reference))
        single = single[single.rep!='memory'].copy()
        single['common'] = single.validation_ms+single.setup_ms
        pool['common'] = pool.setup_ms
        runs = [(n,str(t),g.assign(total=g['ms'+str(t)])) for n,g in single.groupby('n')
                for t in [1,10,25,50,100,250,500,1000]]
        runs += [(n,t,g.assign(total=g.total_ms)) for (n,t),g in pool.groupby(['p','mode'])]
        assert len(runs)==33
        for n, task, g in runs:
            values = g.groupby(['seed','method']).total.median().unstack()
            assert values.notna().all().all()
            med = values.median().sort_values()
            first = med.index[0]
            idx = np.random.default_rng(891715).integers(0,len(values),size=(20000,len(values)))
            draws = {key:np.median(values[key].to_numpy()[idx],axis=1) for key in med.index}
            for other in med.index[1:]:
                low,high = np.percentile(1000*(draws[other]-draws[first]),[2.5,97.5])
                rows.append([label,n,task,first,other,1000*(med[other]-med[first]),low,high])
            if ((n,task) in TASKS or (n in (1000,50000) and task=="1")) and label in ['Linux','R1','R2','R3','Local']:
                a,b = ('Fill','Scan') if n>=1000 else ('batch','full' if task=='near' else 'repeat')
                g = g[g.method.isin([a,b])].copy()
                g['work'] = g.total-g.common
                g['equal'] = g.work+g.groupby(['seed','rep']).common.transform('mean')
                parts.append([label,n,task,a,b,first,*interval(g,a,b,'total'),
                              100*(g.common/g.total).median(),interval(g,a,b,'equal')[0],
                              interval(g,a,b,'work')[0]])
    data = pd.DataFrame(rows,columns='series n task minimum other gap_us lo hi'.split())
    data.to_csv(dest/'series_contrasts.csv',index=False)
    comp = pd.DataFrame(parts,columns='series n task A B fastest gap low high setup_pct equal work'.split())
    comp.to_csv(dest/'stage_times.csv',index=False)
    matrix = data.drop_duplicates(['series','n','task']).pivot(index=['n','task'],
             columns='series',values='minimum')[[label for label,_ in folders]]
    matrix['screen'] = ['shift' if z.minimum.nunique()>1 else 'clear' if (z.lo>0).all()
                        else 'close' for _,z in data.groupby(['n','task'],sort=True)]
    matrix.to_csv(dest/'method_stability.csv')
    print('Workload classification',matrix.screen.value_counts().to_dict())
    return comp


def order_trials(folder,dest):
    data = read(folder,'paired_runs')
    assert len(data)==14400 and set(data.block)==set(range(11,17))
    assert (data.groupby(['block','n','mode','seed','method','place']).size()==10).all()
    rows = []
    for n,task in TASKS:
        g = data[(data.n==n)&(data['mode']==task)].copy()
        a,b = ('Fill','Scan') if n>=1000 else ('batch','full' if task=='near' else 'repeat')
        pair = g.groupby(['block','seed','pair'])
        assert (pair.method.nunique()==2).all() and (pair.place.nunique()==2).all()
        assert len(g)==(4800 if n==10000 else 2400)
        g['lead'] = pair.place.transform('first') == 1
        assert g.lead.all()
        g['first'] = pair.method.transform('first')
        g['equal'] = g.work+pair.common.transform('mean')
        for key, subset in [('all',g)]+[(str(k),v) for k,v in g.groupby('block')]:
            counts = subset.drop_duplicates('seed')
            rows.append([n,task,key,len(subset),a,b,*interval(subset,a,b,'total'),
                         interval(subset[subset['first']==a],a,b,'total')[0],
                         interval(subset[subset['first']==b],a,b,'total')[0],
                         interval(subset,a,b,'equal')[0],*interval(subset,a,b,'isolated'),
                         counts.opsA.sum(),counts.opsB.sum(),counts.saved.sum()])
    d = pd.DataFrame(rows,columns=('n task block measures A B gap low high firstA firstB equal '
                                  'isolated ilow ihigh opsA opsB saved').split())
    d.to_csv(dest/'balanced_order.csv',index=False)
    return d[d.block=='all']


def solver_series(folders,dest):
    rows = []
    for label,directory in folders:
        full = read(directory,'scale')
        ip = full[full.method=='IP'].copy()
        dp = full[full.method=='DP'].set_index(INDEX).sort_index()
        if label=='Initial':
            reference = check(directory/'scale.csv').set_index(INDEX).sort_index().optimum
        assert dp.index.equals(reference.index) and (dp.cost==reference).all()
        g = ip.merge(reference.reset_index(),on=INDEX,validate='1:1')
        assert len(g)==45 and set(g.status)<=set(['optimal','limit'])
        g['series'] = label
        g['proved'] = g.status=='optimal'
        g['match'] = g.cost==g.optimum
        assert g.loc[g.proved,'match'].all() and (g.cost.isna()|(g.cost>=g.optimum)).all()
        g['within_call'] = g.proved & (g.solve<=5000)
        g['within_total'] = g.proved & (g.total<=5000)
        rows.append(g)
    result = pd.concat(rows)
    result.to_csv(dest/'solver_series.csv',index=False)
    return result


def controls(folder,dest,archive):
    t,u = read(folder,'solver_runs'),read(folder,'no_budget')
    assert len(t)==30 and len(u)==5
    plan = {0:2,1:5,2:5,3:5,4:12,5:5}
    assert sorted(zip(t.seed,t.block,t.limit))==[(i,j,plan[j]) for i in range(5) for j in range(6)]
    assert (t.strict==((t.status==0)&(t.solve_ms<=1000*t.limit))).all()
    truth = archive.query('p==32 and n==400').drop_duplicates('seed').set_index('seed')
    assert sorted(u.seed)==list(range(5)) and (u.status==0).all()
    for r in pd.concat([t,u]).itertuples():
        pools,start,target = case(32,400,int(r.seed))
        assert hashlib.sha256(json.dumps(pools).encode()).hexdigest()==r.input_id
        assert (start,target,truth.loc[r.seed,'optimum'])==(r.start,r.target,r.dp)
        assert pd.isna(r.cost) or r.cost>=r.dp
        assert r.status in (0,1)
        if r.status==0:
            assert r.cost==r.dp and abs(r.cost-r.bound)<1.e-5
    summary = []
    for (limit,cpu),v in t.groupby(['limit','affinity']):
        summary.append([limit,cpu,len(v),(v.status==0).sum(),v.strict.sum(),
                        (v.cost==v.dp).sum(),v.cost.isna().sum(),v.solve_ms.median()/1000])
    summary.append(['None',-1,len(u),len(u),'--',len(u),0,u.solve_s.median()])
    pd.DataFrame(summary,columns='limit cpu runs optimal within match missing median_s'.split()
                 ).to_csv(dest/'budget_trials.csv',index=False)
    return summary,u.sort_values('seed')


def tables(stages,paired,archive,summary,u):
    series = []
    for item in paired.itertuples():
        t = stages[(stages.n==item.n)&(stages.task==item.task)].set_index('series')
        label = 'First' if item.n==10000 else item.task.title()
        series.append([item.n,label,item.A.title(),item.B.title(),
                       *[t.loc[key,'fastest'].title() for key in ('Linux','R1','R2')],
                       *[f'{t.loc[key,"gap"]:.2f}' for key in ('R1','R2')],
                       f'{t.loc["R2","setup_pct"]:.1f}',f'{t.loc["R2","equal"]:.2f}'])
    emit('control_ranks',series)
    emit('control_order',[[r.n,'First' if r.n==10000 else r.task.title(),r.measures,
          *[f'{v:.3f}' for v in [r.gap,r.low,r.high,r.firstA,r.firstB,r.isolated,r.ilow,r.ihigh]]]
          for r in paired.itertuples()])
    emit('control_counts',[[k,len(v),v.proved.sum(),v.within_call.sum(),v.within_total.sum(),
          v.match.sum(),(v.cost>v.optimum).sum(),v.cost.isna().sum()]
          for k,v in archive.groupby('series',sort=False)])
    emit('control_limits',[[b,'Free' if a<0 else a,*v,f'{m:.3f}'] for b,a,*v,m in summary])
    rows = []
    for item in u.itertuples():
        r = archive[(archive.p==32)&(archive.n==400)&(archive.seed==item.seed)].set_index('series')
        cells = []
        for name in ['R1','R2']:
            v = r.loc[name]
            cells.extend(['Opt' if v.proved else 'Lim','--' if pd.isna(v.cost) else int(v.cost),
                          f'{v.solve/1000:.3f}'])
        rows.append([item.seed,item.dp,*cells,item.cost,f'{item.solve_s:.3f}',item.nodes])
    emit('control_cases',rows)


if __name__=='__main__':
    local = len(sys.argv)>1
    folder = Path(sys.argv[1]).resolve() if local else BASE/'followup'
    dest = folder/'summary' if local else OUT
    extra = [('Local',folder)] if local else []
    runs = [('R1',BASE/'replication'),('R2',BASE/'followup'),('R3',BASE/'repeat')]+extra
    comp = rankings([('Linux',ROOT)]+[(f'W{i}',BASE/f'windows_{i}') for i in range(1,5)]+runs,dest)
    pairs = order_trials(folder,dest)
    archive = solver_series([('Initial',BASE)]+runs,dest)
    summary, u = controls(folder,dest,archive)
    if not local:
        tables(comp,pairs,archive,summary,u)


