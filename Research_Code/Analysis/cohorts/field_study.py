"""Eligibility, information and workload under historical rankings."""
from itertools import product, combinations
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from temporal.run import K, source, snapshot, features, rank, allocate

OUT = Path('output/field')
tables = {}


def record(name, **row):
    tables.setdefault(name, []).append(row)


def score(x, y, test):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, solver='lbfgs'))
    return model.fit(x, y).predict_proba(test)[:, 1]


def membership(reg, term, mods, exclude, daily):
    return snapshot(reg, daily, term, 20, mods, exclude)


def follow(reg, daily, start, day):
    sub = reg.merge(start.reset_index()[K], on=K, validate='one_to_one')
    return snapshot(sub, daily, start.code_presentation.iloc[0], day, None, set())


def dates(reg, sample):
    df = sample.reset_index()[K].merge(reg, on=K, validate='one_to_one')
    return df.set_index('id_student').loc[sample.index, 'date_unregistration']


def entry(order, orig, held, k, drop=frozenset()):
    chosen = held-drop
    remaining = [v for v in order if v not in drop and v not in chosen]
    chosen = chosen.union(remaining[:k-len(chosen)])
    assert len(chosen) == k
    return len(chosen-orig)


def limits(order, orig, held, k, unknown):
    outsiders = set(order)-orig
    assert held <= orig <= set(order) and unknown <= set(order) and len(order)-len(unknown) >= k
    low = entry(order, orig, held, k, unknown-orig)
    high = entry(order, orig, held, k, unknown & orig)
    left = max(0, k-len(orig-unknown))
    right = min(k-len(held), len(outsiders-unknown))
    return low, high, left, right


def exhaustive():
    for n in range(2, 7):
        cases = subsets = comparisons = 0
        order = list(range(n))
        for states in product('NOH', repeat=n):
            orig = {i for i, x in enumerate(states) if x != 'N'}
            held = {i for i, x in enumerate(states) if x == 'H'}
            for k in range(max(1, len(orig)), n+1):
                for size in range(n-k+1):
                    for u in combinations(order, size):
                        unknown = set(u)
                        lo, hi, l, r = limits(order, orig, held, k, unknown)
                        values, feasible = set(), set(range(k+1))
                        for j in range(size+1):
                            for drop in combinations(u, j):
                                pool = [x for x in order if x not in drop]
                                h = held.difference(drop)
                                filled = list(h)
                                for v in pool:
                                    if len(filled) < k and v not in h:
                                        filled.append(v)
                                values.add(sum(v not in orig for v in filled))
                                count = sum(v in orig for v in pool)
                                feasible &= set(range(k-count, min(k-len(h), len(pool)-count)+1))
                                subsets += 1
                        assert values == set(range(lo, hi+1))
                        assert feasible == set(range(l, r+1))
                        cases += 1
                        comparisons += k+1
        record('enumeration', n=n, cases=cases, completions=subsets, targets=comparisons)


def uk_inputs():
    with source(Path('OULAD'), 'studentRegistration') as f:
        reg = pd.read_csv(f, na_values=['?'])
    with source(Path('OULAD'), 'studentInfo') as f:
        info = pd.read_csv(f, usecols=K+['final_result'])
    full = reg.merge(info, on=K, validate='one_to_one')
    assert len(full) == len(reg) == len(info)
    undated = full.final_result.eq('Withdrawn') & full.date_unregistration.isna()
    for term, sub in full.groupby('code_presentation'):
        record('linkage', term=term, total=len(sub), unknown=int(undated.loc[sub.index].sum()),
               other=int((sub.final_result.ne('Withdrawn') & sub.date_unregistration.notna()).sum()))
    groups = []
    with source(Path('OULAD'), 'studentVle') as f:
        for x in pd.read_csv(f, usecols=K+['date','sum_click'], chunksize=350000):
            groups.append(x[x.date.between(0,83)].groupby(K+['date']).sum_click.sum())
    daily = pd.concat(groups).groupby(level=list(range(4))).sum().reset_index()
    return reg, daily, full.loc[undated, K]


def test_orders(reg, daily, a, b, mods):
    c, d = (follow(reg, daily, x, 41) for x in (a,b))
    early, _ = rank(a, b, reg, 20, mods)
    late, _ = rank(c, d, reg, 41, mods)
    assert not set(a.index) & set(b.index)
    return list(early.index), list(late.index)


def policy(term, early, order, unknown, y):
    k = (len(early)+9)//10
    m = (k+2)//5
    orig = set(early[:k]) & set(order)
    active = set(order)
    top = set(order[:k])
    carry = orig.union([v for v in order if v not in orig][:k-len(orig)])
    assert len(carry) == k
    for pct in (0,25,50,75,100):
        held = set(early[:(k*pct+99)//100]) & active
        free, fixed, l, r = allocate(orig, order, held, k, m)
        observed = len(free-orig)
        assert observed == entry(order, orig, held, k)
        raw = len(top-orig)-len(held-top)
        lo, hi, left, right = limits(order, orig, held, k, unknown)
        robust = set(range(left,right+1))
        for scenario, drop in [('record',set()),('all',unknown),('orig',unknown & orig),('out',unknown-orig)]:
            kept = [v for v in order if v not in drop]
            h = held-drop
            actual, target, a, b = allocate(orig-drop, kept, h, k, m)
            estimate = len(set(kept[:k])-orig)-len(h-set(kept[:k]))
            e = len(actual-orig)
            assert lo <= e <= hi
            record('corners', term=term, pct=pct, scenario=scenario, dropped=len(drop),
                   held=len(h), target=m, lower=a, upper=b, entrants=e,
                   shift=m-e if target is not None else None, naive=m-estimate if target is not None else None)
        seq = [x for x in order if x in orig]
        f = len(held)
        count_lo = entry(order, orig, set(seq[len(seq)-f:]), k)
        count_hi = entry(order, orig, set(seq[:f]), k)
        assert count_lo <= observed <= count_hi
        positions = [i+1 for i,v in enumerate(x for x in order if x not in held) if v not in orig]
        wrong = defer = stable = pivotal = 0
        for target in range(l, r+1):
            direction = int(np.sign(target-observed))
            first = 0 if target == 0 else f+positions[target-1]
            second = f+positions[target] if target < len(positions) else len(order)+1
            check = 1 if k < first else (-1 if k >= second else 0)
            assert direction == check
            wrong += int(np.sign(target-raw) != direction)
            defer += int(count_lo != count_hi and count_lo <= target <= count_hi)
            if target in robust:
                stable += int(lo == hi or target < lo or target > hi)
                pivotal += int(lo < target < hi)
        for side in ('orig','out'):
            removed = (unknown & orig) if side=='orig' else (unknown-orig)
            todo = [x for x in order if x in removed]
            todo.sort(key=lambda x:x not in held)
            drop = removed.copy()
            for j in range(len(todo)+1):
                bound = entry(order,orig,held,k,drop)
                record('checks', term=term, pct=pct, side=side, verified=j, limit=bound)
                if j < len(todo):
                    drop.remove(todo[j])
        record('directions', term=term, pct=pct, k=k, held=f, n_unknown=len(unknown),
               orig_unknown=len(orig & unknown), held_unknown=len(held & unknown),
               selected_unknown=len(free & unknown), entrants=observed, target=m, lo=lo, hi=hi,
               left=left, right=right, robust=len(robust), stable=stable, opposed=pivotal,
               feasible=r-l+1, wrong=wrong, defer=defer, count_low=count_lo, count_high=count_hi)
        for rule, chosen in [('carry',carry),('rank',free),('quota',fixed)]:
            if chosen is not None:
                record('policies', term=term, pct=pct, rule=rule, entrants=len(chosen-orig),
                       displaced=len(orig-chosen), changed=len(chosen-free),
                       exits=int(y.loc[list(chosen)].sum()), unknown=len(chosen & unknown))


def compare(term, version, a, b, reg, daily, mods):
    early, late = test_orders(reg, daily, a, b, mods)
    k = (len(early)+9)//10
    m = (k+2)//5
    orig = set(early[:k]) & set(late)
    held = set(early[:(3*k+3)//4]) & set(late)
    free, fixed, lower, upper = allocate(orig, late, held, k, m)
    record('transfer', term=term, version=version, train=len(a), start=len(b), end=len(late), k=k,
           held=len(held), lower=lower, upper=upper, m=m, entrants=len(free-orig),
           shift=m-len(free-orig) if fixed is not None else None)
    return early, late

def forecast(term, reg, daily, a, b, mods):
    errors = []
    for day in (20,41,62,83):
        train, test = (follow(reg,daily,z,day) for z in (a,b))
        y, z = [dates(reg,w).between(day+1,day+21).astype(int) for w in (train,test)]
        event_day = dates(reg,train)[y.eq(1)].value_counts()
        record('windows',term=term,day=day,training=len(train),events=int(y.sum()),
               peak_day=int(event_day.index[0]),peak_count=int(event_day.iloc[0]),test=len(test),observed=int(z.sum()))
        rates = y.groupby(train.code_module).mean()
        pred = {'mean':np.full(len(test), y.mean()), 'module':test.code_module.map(rates).to_numpy(),
                'activity':score(features(train, mods),y,features(test, mods))}
        k = (len(test)+9)//10
        key = np.random.default_rng(2600+day).permutation(len(test))
        idx = np.lexsort((key,-pred['activity']))[:k]
        slices = {'pool':np.arange(len(test)), 'list':idx, 'booked':idx[:(3*k+3)//4]}
        for group, ix in slices.items():
            outcome = z.to_numpy()[ix]
            for model, p in pred.items():
                estimates = p[ix]
                record('forecasts', term=term, day=day, group=group, model=model, n=len(ix),
                       events=int(outcome.sum()), expected=estimates.sum(),
                       bias=(estimates-outcome).mean(), absolute=abs(estimates.sum()-outcome.sum()),
                       brier=np.mean((estimates-outcome)**2))
        errors.append(pd.DataFrame({model:(p-z.to_numpy())**2 for model,p in pred.items()}, index=test.index))
    data = pd.concat(errors)
    groups = data.groupby(level=0)
    totals = groups.sum().to_numpy()
    counts = groups.size().to_numpy()
    rng = np.random.default_rng(61042)
    boot = []
    for _ in range(100):
        sample = rng.integers(0,len(counts),(20,len(counts)))
        boot.append(totals[sample].sum(axis=1)/counts[sample].sum(axis=1)[:,None])
    boot = np.vstack(boot)
    for i,name in enumerate(('mean','module')):
        low, high = np.quantile(boot[:,2]-boot[:,i],[.025,.975])
        record('paired_loss', term=term, comparator=name, students=len(counts), rows=len(data),
               difference=(data.activity-data[name]).mean(), low=low, high=high)


def replay():
    reg,daily,unknown = uk_inputs()
    first = set()
    for term in 'BJ':
        old, new = '2013'+term, '2014'+term
        exclude = set(reg.loc[reg.code_presentation==old,'id_student'])
        a = membership(reg,old,None,set(),daily)
        mods = sorted(a.code_module.unique())
        b = membership(reg,new,mods,exclude,daily)
        early, late = compare(term,'reference',a,b,reg,daily,mods)
        d = follow(reg,daily,b,41)
        y = dates(reg,d).between(42,120).astype(int)
        u, v = [set(x.reset_index()[K].merge(unknown,on=K).id_student) for x in (a,b)]
        assert v <= set(late)
        k = (len(b)+9)//10
        record('cohort',term=term,train_unknown=len(u), test_unknown=len(v), overlap=len(first & set(b.index)),
               initial=len(early),final=len(late),lost=len(set(early[:k])-set(late)),events=int(y.sum()))
        policy(term,early,late,v,y)
        compare(term,'dated',a.drop(index=list(u)),b.drop(index=list(v)),reg,daily,mods)
        if term=='J':
            compare(term,'disjoint',a,b[~b.index.isin(first)],reg,daily,mods)
        first.update(b.index)
        forecast(term,reg,daily,a,b,mods)
        prior = reg.code_presentation.str.startswith('2013')
        if term=='J':
            prior |= reg.code_presentation.eq('2014B') & reg.date_registration.le(20)
        current = reg.code_presentation.eq(new) & reg.date_registration.le(20) & (
            reg.date_unregistration.isna() | reg.date_unregistration.gt(20))
        avoid = set(reg.loc[prior | (current & reg.code_module.ne('CCC')),'id_student'])
        ccc = membership(reg,new,['CCC'],avoid,daily)
        compare(term,'CCC',a,ccc,reg,daily,mods)
        for mod in mods:
            other = [v for v in mods if v!=mod]
            training = a[a.code_module!=mod]
            test = b[b.code_module==mod]
            compare(term,mod,training,test,reg,daily,other)


def upv():
    studies = {}
    for year in (2018,2021,2022):
        folder = 'historical/data' if year==2018 else 'data'
        prefixes = ('pft_events','pft_days_logged','pft_assignment_submissions','pft_test_submissions')
        cols = [f'{p}_{year}_{m}' for p in prefixes for m in range(9,13)]
        raw = pd.read_csv(Path(folder)/f'dataset_{year}_hash.zip',sep=';',encoding='latin1',decimal=',',
                          usecols=['dni_hash','baja_fecha']+cols)
        raw['exit'] = pd.to_datetime(raw.baja_fecha, errors='raise')
        g = raw.groupby('dni_hash')
        x = g.exit.min().to_frame()
        jan = pd.Timestamp(year+1,1,1)
        first = x.exit.between(f'{year}-09-01',f'{year}-12-31')
        spring = x.exit.between(jan,f'{year+1}-03-31')
        record('years',year=year,students=len(x),autumn=int(first.sum()),spring=int(spring.sum()),
               before=int(x.exit.lt(f'{year}-09-01').sum()),missing=int(raw[cols].isna().sum().sum()))
        totals = g[cols].sum().fillna(0)
        assert (totals>=0).all().all()
        for month in (10,12):
            active = x.exit.isna() | x.exit.ge(pd.Timestamp(year,month+1,1) if month==10 else jan)
            if year!=2018:
                active &= ~x.index.isin(training_ids)
            features_at_date = pd.DataFrame({p:np.log1p(totals[[f'{p}_{year}_{m}' for m in range(9,month+1)]].sum(axis=1))
                                            for p in prefixes})
            studies[year,month] = (features_at_date[active],spring[active].astype(int),x.exit[active])
        if year==2018:
            training_ids = x.index
    for year in (2021,2022):
        orders, scores = [], []
        for month in (10,12):
            x,y,_ = studies[2018,month]
            test,actual,days = studies[year,month]
            pred = score(x,y,test)
            ids = test.index[np.argsort(-pred,kind='stable')]
            orders.append(list(ids))
            scores.append(pd.Series(pred,index=test.index))
            k = (len(ids)+9)//10
            record('annual_fit',year=year,month=month,train=len(x),test=len(ids),events=int(actual.sum()),
                   selected=int(actual.loc[ids[:k]].sum()),brier=np.mean((pred-actual.to_numpy())**2),
                   tie=int((pred==np.sort(pred)[-k]).sum()))
        early,late = orders
        assert set(late)<=set(early)
        k = (len(early)+9)//10
        m = (k+2)//5
        orig = set(early[:k]) & set(late)
        for seed in range(100):
            rng = np.random.default_rng(70100+seed)
            key = pd.Series(rng.permutation(len(scores[0])), index=scores[0].index)
            start = list(scores[0].index[np.lexsort((key.to_numpy(),-scores[0].to_numpy()))])
            for mode in ('shared','renewed'):
                key2 = key.loc[scores[1].index].to_numpy() if mode=='shared' else rng.permutation(len(scores[1]))
                end = list(scores[1].index[np.lexsort((key2,-scores[1].to_numpy()))])
                survivors = set(start[:k]) & set(end)
                locked = set(start[:(3*k+3)//4]) & set(end)
                chosen, exact, _, _ = allocate(survivors,end,locked,k,m)
                record('tie_keys',year=year,seed=seed,mode=mode,entrants=len(chosen-survivors),
                       feasible=int(exact is not None),shift=m-len(chosen-survivors) if exact is not None else None)
        peak = days[actual.eq(1)].value_counts().idxmax()
        for pct in (0,25,50,75,100):
            held = set(early[:(k*pct+99)//100]) & set(late)
            free,fixed,l,r = allocate(orig,late,held,k,m)
            for name,group in [('rank',free),('quota',fixed)]:
                if group is None:
                    continue
                events = days.loc[list(group)][actual.loc[list(group)].eq(1)]
                record('annual',year=year,pct=pct,rule=name,k=k,m=m,held=len(held),exits=k-len(orig),
                       entrants=len(group-orig),events=len(events),peak=str(peak.date()),
                       all_peak=int(days.eq(peak).sum()),off_peak=int(events.ne(peak).sum()))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    replay()
    upv()
    exhaustive()
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,na_rep='NA',float_format='%.12g')
        print(name,len(rows))

