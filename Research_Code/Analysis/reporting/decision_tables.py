"""Typeset allocation examples and the paired calendar and timing contrasts."""
from pathlib import Path
from math import inf
import csv
import json
import pandas as pd
import numpy as np

D = Path(__file__).resolve().parent
OUT = D/'output'


def emit(key,rows):
    with (OUT/(key+'.tex')).open('w',encoding='utf8') as f:
        for row in rows:
            print(' & '.join(map(str,row))+r' \\',file=f)


def examples():
    single = json.loads((OUT/'single_counts.json').read_text())
    labels = ['Direction (Proposition 1)','Equal-size register pairs (Proposition 2)',
              'Edit paths (Proposition 3)','Exchange paths (Proposition 4)']
    emit('small_registers',[[label,f'{single[key]:,}',0] for label,key in zip(labels,['directions','pairs','edits','exchange'])])
    census,pools,local = json.loads((OUT/'multi_counts.json').read_text())
    rows = [r[1:] for r in census]
    rows.append([sum(x) for x in zip(*rows)])
    emit('small_pools',[[label,*[f'{z:,}' for z in r]] for label,r in zip(['Two','Three','Combined'],rows)])
    emit('greedy_costs',[[name,k,' '.join(word.replace('O','A')),*[q[str(j)] for j in range(3)]]
                         for name,(word,k),q in zip(['First','Second'],pools,local)])
    comparison = pd.read_csv(OUT/'representations.csv')
    emit('representation_rows',[[label,*[f'{i:,}' for i in ns]] for label,*ns in comparison.itertuples(index=False,name=None)])
    summaries = []
    data = pd.read_csv(OUT/'ranks/boundaries.csv' if (OUT/'ranks/boundaries.csv').exists() else D/'evidence/boundaries.csv')
    for term,code in [('February','B'),('October','J')]:
        q = data[(data.term==code)&(data.M==((data.k+2)//5))].iloc[0]
        summaries.append([term,q.k,q.M,q.A,q.core,q.F,q.A-q.core,q.A-q.F,q.S1,q.S2,q.A+q.M-q.k])
    emit('boundaries_matched',summaries)
    with (OUT/'inverted.csv').open(newline='') as f:
        masses = list(csv.DictReader(f))
    quantiles = []
    for term,code in [('February','B'),('October','J')]:
        for state in ['expand','restrict']:
            g = [r for r in masses if r['term']==code and r['sign']==state]
            total = sum(int(r['mass']) for r in g)
            def quantile(p,label='opposite_swaps'):
                count = 0
                for r in sorted(g,key=lambda row:int(row[label])):
                    count += int(r['mass'])
                    if count*4>=p*total:
                        return int(r[label])
            rates = [f"{100*sum(int(r['mass']) for r in g if int(r['opposite_swaps'])<=z)/total:.2f}"+r'\%' for z in (2,5)]
            quantiles.append([term,'Expansion' if state=='expand' else 'Restriction',quantile(2,'first_swaps'),
                              f'{quantile(2)} [{quantile(1)}, {quantile(3)}]',*rates])
    emit('conditional_swaps',quantiles)


def calendars():
    file = OUT/'ranks/calendar_grid.csv'
    data = pd.read_csv(file if file.exists() else D/'evidence/calendar_grid.csv')
    keys = ['term','blend','transfer','share']
    assert len(data)==1200 and not data.duplicated(keys+['core']).any()
    assert (data.groupby(keys)[['K','held','lo','hi','target','E']].nunique()==1).all().all()
    assert data.status.eq('infeasible').equals(~data.target.between(data.lo,data.hi))
    assert data.swaps.notna().equals(data.target.between(data.reachable_min,data.reachable_max))
    assert data.swaps.eq(0).equals(data.target.eq(data.E))
    costs = data.pivot(index=keys,columns='core',values='swaps').fillna(inf).values
    assert (costs[:,1:]>=costs[:,:-1]).all()
    comparisons = []
    for term, label in [('B','February'),('J','October')]:
        grid = data[data.term==term].pivot(index=keys,columns='core',values='swaps')
        for before,after in [(0,25),(25,50),(50,75)]:
            start,end = grid[before],grid[after]
            total = start.notna().sum()
            lost = (start.notna() & end.isna()).sum()
            increased = (start<end).sum()
            same = (start==end).sum()
            assert total==lost+increased+same
            comparisons.append([label,before,after,total,lost,increased,same])
    pd.DataFrame(comparisons,columns='Intake From To Reachable Lost Costlier Unchanged'.split()).to_csv(
        OUT/'article/Table_7.csv',index=False)
    aggregate = []
    for term,g in data.groupby('term'):
        for core,h in g.groupby('core'):
            p = h[h.status=='positive']
            aggregate.append([term,core,len(h),*[int(sum(h.status==v)) for v in ['infeasible','unreachable','current','positive']],
                              f'{p.swaps.median():g}' if len(p) else '--',int(p.swaps.max()) if len(p) else '--'])
    emit('protection_counts',aggregate)
    pd.DataFrame(aggregate,columns='term core queries infeasible unreachable current positive median maximum'.split()).to_csv(OUT/'core_sensitivity.csv',index=False)
    sample = data.query('core==50 and share==20')
    rows = []
    for (term,transfer),g in sample.groupby(['term','transfer']):
        g = g.sort_values('blend')
        r = g.iloc[0]
        rows.append([term,r['shift'],r.lo,r.hi,*[int(v) for v in g.E],
                     *[int(v) if not pd.isna(v) else r'$\infty$' for v in g.swaps]])
    emit('calendar_rows',rows)
    print('Calendar queries',len(data),'profiles',len(sample)*4,'profile entries',
          int(data.query('share==20').profile_size.sum()),'replayed swaps',int(data.swaps.sum()))


def timings():
    t = pd.read_csv(OUT/'order_effects.csv')
    rows = []
    for x in t.itertuples():
        rows.append([x.p,x.workload.capitalize(),x.other.capitalize(),
                     *[f'{z:.3f}' for z in (x.gap,x.low,x.high)],f'{x.setup_pct:.2f}',
                     *[f'{z:.3f}' for z in (x.balanced,x.lower,x.upper,x.batch_first,x.other_first)]])
    emit('balanced_contrasts',rows)
    x = pd.read_csv(OUT/'early_order.csv')
    emit('early_differences',[[label,*[f'{v:.3f}' for v in values]] for label,*values in x.itertuples(index=False,name=None)])
    t = pd.read_csv(OUT/'limit_profile.csv')
    r = []
    for label,seconds in [('Original',5),('Control',2),('Repeat',5),('Control',8)]:
        g = t[(t.series==label)&(t.seconds==seconds)].sort_values('seed')
        assert len(g)==5
        r.append([label,seconds,*[f'{v/1000:.3f}' for v in g.elapsed],int((g.status=='optimal').sum())])
    emit('budget_rows',r)



def phases():
    keys = ['p','n','seed','start','target']
    frames = {}
    for label, directory in [('Initial',D/'performance'),('R1',D/'performance/replication'),('R2',D/'performance/followup')]:
        df = pd.read_csv(directory/'scale.csv', float_precision='round_trip')
        frames[label] = {k:v.set_index(keys).sort_index() for k,v in df.groupby('method')}
    ids = frames['Initial']['DP'].index
    assert ids.is_unique and len(ids)==45
    common = set(ids)
    for pair in frames.values():
        assert all(ids.equals(v.index) for v in pair.values())
        common &= set(pair['IP'].query("status=='optimal'").index)
    rows = []
    for label, pair in frames.items():
        censored = pair['IP'].query("status=='limit'").index
        for group, subset in [('All',ids),('Joint',sorted(common)),('Limit',censored)]:
            for method in ('DP','IP'):
                g = pair[method].loc[list(subset)]
                returned = g[g.cost.notna()]
                assert g.cost.notna().equals(g.replay.notna())
                def median(column, data=g):
                    return f'{data[column].median():.3f}' if len(data) else '--'
                rows.append([label,group,method,len(g),len(returned),median('setup'),
                             median('solve'),median('path',returned),median('replay',returned)])
    with (OUT/'article/Table_8.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('Series Set Method Cases Paths Setup Solve Extract Replay'.split())
        writer.writerows(rows)


if __name__=='__main__':
    examples()
    calendars()
    timings()
    phases()
