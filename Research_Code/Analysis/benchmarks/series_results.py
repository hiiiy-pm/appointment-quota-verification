"""Summarise order balance, returned paths and matched time budgets."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from performance_controls import read, OUT, BASE, interval, controls, order_trials, case, INDEX
from decision_tables import emit

TRIALS = BASE/'interleaved'
SIZES = [1000,10000,50000,4,16]
LABELS = ['1,000','10,000','50,000','4 near','16 one']


def orders(folder, dest):
    data = pd.concat([read(folder,'paired'+str(b)) for b in (31,32,33)])
    assert len(data)==9600 and set(data['size'])==set(SIZES)
    rows = []
    for n in SIZES:
        a,b = ('Fill','Scan') if n>=1000 else ('batch','full' if n==4 else 'repeat')
        g = data[data['size']==n].copy()
        assert sorted(g.seed.unique())==list(range(20 if n>=1000 else 10))
        assert set(g.method)=={a,b} and set(g.block)=={31,32,33}
        assert g.groupby(['seed','block','method','place']).size().eq(10).all()
        pair = g.groupby(['block','seed','pair'])
        assert pair.method.nunique().eq(2).all() and pair.place.nunique().eq(2).all()
        assert np.allclose(g.total,g.common+g.work)
        g['first'] = pair.method.transform('first')
        for k,z in [('all',g)]+list(g.groupby('block')):
            rows.append([n,k,a,b,len(z),*interval(z,a,b,'total'),
                         *[interval(z[z['first']==m],a,b,'total')[0] for m in (a,b)],
                         *interval(z,a,b,'prepared'),z.saved.median(),z.opsA.median(),z.opsB.median()])
    d = pd.DataFrame(rows,columns='n block A B calls gap lo hi firstA firstB prepared plo phi saved opsA opsB'.split())
    d.to_csv(dest/'order_blocks.csv',index=False)
    return d[d.block=='all']


def budgets(folder,dest,archive):
    d = read(folder,'experiment')
    schedule = json.loads((folder/'plan.json').read_text())['budgets']
    assert schedule==d[['p','n','seed','limit']].values.tolist()
    assert sorted(schedule)==sorted([[p,n,i,t] for p,n in [(8,1000),(32,400)]
                                     for i in range(5) for t in (0,5,12)])
    truth = archive.query("series=='Initial'").set_index(INDEX).optimum
    for r in d.itertuples():
        pools,e,q = case(r.p,r.n,r.seed)
        assert hashlib.sha256(json.dumps(pools).encode()).hexdigest()==r.fingerprint
        assert (e,q)==(r.start,r.target) and truth.loc[r.p,r.n,r.seed,e,q]==r.oracle
        assert r.status in (0,1) and (r.limit or r.status==0)
        assert pd.isna(r.cost) or (r.cost>=r.oracle and r.dual<=r.oracle+1e-5)
        if r.status==0:
            assert r.cost==r.oracle and abs(r.dual-r.oracle)<1e-5
    d['strict'] = d.status.eq(0)&d.wall.le(d.limit)
    rows = []
    def add(name,p,t,g):
        rows.append([name,p,t,len(g),g.status.eq(0).sum(),int(g.strict.sum()) if t else '--',
                     g.cost.eq(g.oracle).sum(),g.cost.gt(g.oracle).sum(),g.cost.isna().sum(),g.wall.median()])
    for name,path in [('A',BASE/'followup'),('B',BASE/'repeat')]:
        t = read(path,'solver_runs').rename(columns={'dp':'oracle'})
        t['wall'] = t.solve_ms/1000
        for k,g in t.groupby('limit'):
            add(name,32,k,g)
        u = read(path,'no_budget').rename(columns={'dp':'oracle','solve_s':'wall'})
        add(name,32,0,u)
    for (p,t),g in d.groupby(['p','limit'],sort=True):
        add('C',p,t,g)
    totals = pd.DataFrame(rows,columns='trial pools limit calls optimal within match longer missing median'.split())
    totals.to_csv(dest/'budget_comparison.csv',index=False)
    return totals,d


def changes(archive,dest):
    x,y = [archive[archive.series==name].set_index(INDEX).sort_index() for name in ('R2','R3')]
    assert x.index.equals(y.index)
    cols = ['status','solve','cost','match','proved','within_call','total','optimum']
    z = x[cols].join(y[cols],lsuffix='_R2',rsuffix='_R3')
    z.to_csv(dest/'matched_systems.csv')
    return z[(x.status!=y.status)|(x.cost.fillna(-1)!=y.cost.fillna(-1))].reset_index()


def report(paired,roll,diag,changed):
    t = read(OUT,'stage_times')
    rows = []
    for n,name in zip(SIZES,LABELS):
        mode = '1' if n>=1000 else 'near' if n==4 else 'one'
        z = t[(t.n==n)&(t.task==mode)].set_index('series')
        y = z.loc['R3']
        rows.append([name,y.A.title(),y.B.title(),*[f'{z.loc[k,"gap"]:.2f}' for k in ['R2','R3']],
                     f'{y.low:.2f}',f'{y.high:.2f}',f'{y.setup_pct:.1f}',f'{y.equal:.2f}'])
    emit('short_tasks',rows)
    emit('short_order',[[name,r.calls,*[f'{v:.3f}' for v in
        [r.firstA,r.firstB,r.gap,r.lo,r.hi,r.prepared,r.plo,r.phi]]]
        for name,r in zip(LABELS,paired.itertuples())])
    def cost(x):
        return '--' if pd.isna(x) else int(x)
    emit('return_changes',[[r.p,r.n,r.seed,r.optimum_R2,r.status_R2.title(),cost(r.cost_R2),
        f'{r.solve_R2/1000:.3f}',r.status_R3.title(),cost(r.cost_R3),f'{r.solve_R3/1000:.3f}']
        for r in changed.itertuples()])
    emit('trial_summary',[[r.trial,r.pools,r.limit or 'None',r.calls,r.optimal,r.within,r.match,
        r.longer,r.missing,f'{r.median:.3f}'] for r in roll.itertuples()])
    old = read(TRIALS,'unrestricted_counts').set_index('seed')
    a,b = [read(BASE/k,'no_budget').set_index('seed') for k in ['followup','repeat']]
    rows = []
    for i in range(5):
        z = diag[(diag.p==32)&(diag.seed==i)].set_index('limit')
        assert (z.fingerprint==old.loc[i,'input_id']).all()
        assert old.loc[i,'input_id']==a.loc[i,'input_id']==b.loc[i,'input_id']
        rows.append([i,int(z.loc[0,'oracle']),*[f'{v:.3f}' for v in
                    [a.loc[i,'solve_s'],b.loc[i,'solve_s'],z.loc[0,'wall']]],
                    int(old.loc[i,'iterations']),*[int(z.loc[j,'iterations']) for j in [0,12,5]],cost(z.loc[5,'cost'])])
    emit('iteration_counts',rows)


if __name__=='__main__':
    live = len(sys.argv)>1
    folder = Path(sys.argv[1]).resolve() if live else TRIALS
    dest = folder/'summary' if live else OUT
    archive = read(dest,'solver_series')
    if not live:
        rep = OUT/'repeat'
        rep.mkdir(exist_ok=True)
        controls(BASE/'repeat',rep,archive)
        order_trials(BASE/'repeat',rep)
    paired = orders(folder,dest)
    roll,diag = budgets(folder,dest,archive)
    changed = changes(archive,dest)
    if not live:
        report(paired,roll,diag,changed)

