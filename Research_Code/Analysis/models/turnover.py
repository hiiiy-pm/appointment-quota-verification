"""List membership under replacement limits and first-round commitments."""

import study
import rankings as r
from rankings import np, pd, e, root, require, sys, json
import itertools
import csv
import io

B = 2000
DESIGNS = list(itertools.product(['all', 'refit'], ['V10', 'T10', 'V26', 'T26'], ['G', 'S']))
JOBS = [(*k, 0) for k in DESIGNS] + [
    (*k, s) for s in range(1, 11) for k in DESIGNS if k[1:] in [('V10','G'),('T10','S')]
]


def choose(score, k, base=None, m=None):
    ix = np.argsort(-score, kind="stable")
    z = np.zeros(len(score), bool)
    if base is None:
        z[ix[:k]] = True
    else:
        require(0 <= m <= min(k, len(score) - k) and base.sum() == k, "budget")
        z[ix[base[ix]][: k - m]] = True
        z[ix[~base[ix]][:m]] = True
        require((z & ~base).sum() == m, "turnover")
    require(z.sum() == k, "length")
    return z


def metrics(y, b, z):
    hits = lambda mask: int(y[mask].sum())
    h = hits(z & ~b)
    d = hits(b & ~z)
    require(h - d == hits(z) - hits(b), "identity")
    return [hits(z), hits(z & b), h, d, h - d]


def encode(rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def reserve(score, k, first, base=None, m=None):
    """Keep the named first round and rank remaining eligible students."""
    order = np.argsort(-score, kind="stable")
    z = first.copy()
    if base is None:
        z[order[~first[order]][:k-first.sum()]] = True
    else:
        require(np.all(~first | base) and 0 <= m <= k-first.sum(), "feasibility")
        z[order[(base & ~first)[order]][:k-first.sum()-m]] = True
        z[order[~base[order]][:m]] = True
        require((z & ~base).sum() == m, "reserved_budget")
    require(z.sum() == k and np.all(z[first]), "commitment")
    return z


def main(status):
    def table(name):
        x = pd.read_csv(study.RESULTS / (name + '.csv'))
        if 'q' in x:
            x = x.loc[x.q == 10]
        return x.set_index(['pop','spec','cv','seed','source'], verify_integrity=True)
    perf, lists = table('main/performance'), table('main/lists')
    cells = pd.read_csv(study.RESULTS / 'cells.csv').set_index(['pop','spec','cv'])
    src = e.source(study.inputs())
    a, c = (e.read(t, src[t]) for t in (2021, 2022))
    hashes = json.loads((root / 'hashes.json').read_text())
    require(all(e.state[t + '_sha256'] == h for t, h in hashes.items()), "inputs")
    status["same_data"] = True
    e.prepare(a, c)
    require(e.state['leave_match'] and not e.state.get('conflicts'), "cohort")
    del c
    rows, uncertainty, locked, matched = [], [], [], []
    cache = study.prediction_cache()
    for idx, key in enumerate(JOBS):
        pop, spec, cv, seed = key
        status["stage"] = "_".join(map(str, key))
        print(status["stage"], flush=True)
        d = (a if pop == 'all' else a[~a.leave]).sort_index()
        g = d.index.to_numpy()
        y = d.event.to_numpy(dtype=np.int64)
        n = len(y)
        k = (n + 9) // 10
        model = r.GroupKFold if cv == 'G' else r.StratifiedGroupKFold
        folds = list(model(5, shuffle=bool(seed), random_state=seed or None).split(d, y, g))
        scores, selects = {}, {}
        for name in ['L', 'LW', 'W']:
            cols = r.specs[spec] + r.plan(d)[name]
            file = cache / (status["stage"] + name + ".npy") if cache else None
            p = (np.load(file, allow_pickle=False) if file and file.is_file()
                 else e.predict(d[cols], y, g, folds=folds))
            require(p.shape == y.shape and np.isfinite(p).all(), "scores")
            ix = key + (name,)
            assert abs(r.roc_auc_score(y,p) - perf.loc[ix, 'auc']) <= 1e-8
            scores[name] = p
            selects[name] = choose(p,k)
            assert y[selects[name]].sum() == lists.loc[ix, 'hits']
            status["current_matches"] += 1
        base = selects['L']
        bcase = int(y[base].sum())
        m = [int((selects[s] & ~base).sum()) for s in ('LW','W')]
        cap = min(m)
        rec = dict(pop=pop, spec=spec, cv=cv, seed=seed, seats=k, baseline_cases=bcase)
        def result(rule, sizes):
            rr = dict(rec,rule=rule)
            omitted = base.copy()
            for name, number in zip(('LW','W'), sizes):
                z = choose(scores[name], k, base, number)
                if number == m[['LW','W'].index(name)]:
                    assert np.array_equal(z, selects[name])
                rr[name+'_changed'] = number
                rr[name+'_in'] = int(y[z & ~base].sum())
                rr[name+'_out'] = int(y[base & ~z].sum())
                rr[name+'_hits'] = int(y[z].sum())
                omitted &= ~z
            rr['jointly_omitted_students'] = int(omitted.sum())
            rr['jointly_omitted_cases'] = int(y[omitted].sum())
            for metric in ('in','out','hits'):
                rr['W_minus_LW_'+metric] = rr['W_'+metric] - rr['LW_'+metric]
            assert rr['W_minus_LW_hits'] == rr['W_minus_LW_in'] - rr['W_minus_LW_out']
            rows.append(rr)
            return rr
        raw = result('as_ranked',m)
        if not seed:
            assert raw['jointly_omitted_cases'] == cells.loc[key[:3], 'L_only']
        for pct in (50,75,100):
            rr = result('matched_'+str(pct), [cap*pct//100]*2)
            if not seed:
                size = cap*pct//100
                both = [choose(scores[s], k, base, size) for s in ('LW','W')]
                matched.append([pop, spec, cv, k, pct, size, bcase,
                                *metrics(y, base, both[0]), *metrics(y, base, both[1]),
                                -rr['W_minus_LW_hits'], rr['jointly_omitted_cases']])
        first = choose(scores['L'], (n+19)//20)
        for tag in ('LW', 'W'):
            free = selects[tag]
            fixed = choose(scores[tag], k, base, cap)
            promise = reserve(scores[tag], k, first)
            joint = reserve(scores[tag], k, first, base, cap)
            require(np.array_equal(fixed & ~base, joint & ~base), "same_entrants")
            lost = first & ~fixed
            displaced = fixed & ~joint
            require(np.array_equal(joint & ~fixed, lost)
                    and lost.sum() == displaced.sum(), "restored_places")
            locked.append(dict(
                rec, source=tag, first=int(first.sum()), M=cap, first_hits=int(y[first].sum()),
                natural_lost=int((first & ~free).sum()), matched_lost=int(lost.sum()),
                restored_cases=int(y[lost].sum()), displaced_cases=int(y[displaced].sum()),
                natural_hits=int(y[free].sum()), matched_hits=int(y[fixed].sum()),
                protected_hits=int(y[promise].sum()), protected_changes=int((promise & ~base).sum()),
                both_hits=int(y[joint].sum())))
        for pct in (5,10,15):
            budget = k*pct//100
            result('fixed_'+str(pct)+'pct_seats', [budget]*2)
            result('at_most_'+str(pct)+'pct_seats', [min(budget,mm) for mm in m])
        if not seed:
            # Paired student bootstrap conditional on the estimated ranking scores.
            rng = np.random.default_rng(20261222 + idx)
            orders = [np.argsort(-scores[s],kind='stable') for s in ('L','LW','W')]
            samples = np.zeros((B,5),dtype=np.int64)
            for i in range(B):
                w = np.bincount(rng.integers(n,size=n),minlength=n)
                def first(order):
                    counts = w[order]
                    j = np.searchsorted(np.cumsum(counts), k, side='left')
                    use = order[:j+1]
                    kept = np.zeros(n,dtype=np.int64)
                    kept[use] = counts[:j+1]
                    kept[order[j]] -= kept.sum() - k
                    return kept
                l,lw,wi = map(first,orders)
                outside = w-l
                lw_extra = np.maximum(lw-l,0)
                wi_extra = np.maximum(wi-l,0)
                limit = min(lw_extra.sum(),wi_extra.sum())
                def count(order, group, num):
                    if num == 0:
                        return 0
                    cnt = group[order]
                    j = np.searchsorted(np.cumsum(cnt),num,side='left')
                    return y[order[:j]] @ cnt[:j] + y[order[j]]*(num-cnt[:j].sum())
                inside_diff = count(orders[2],l,k-limit)-count(orders[1],l,k-limit)
                outside_diff = count(orders[2],outside,limit)-count(orders[1],outside,limit)
                samples[i,:] = [y @ (wi_extra-lw_extra),outside_diff,inside_diff+outside_diff,
                                y @ np.maximum(l-np.maximum(lw,wi),0),limit]
            vals = [raw['W_minus_LW_in'],rr['W_minus_LW_in'],rr['W_minus_LW_hits'],
                    raw['jointly_omitted_cases'],cap]
            for col,label in enumerate(['raw_entrants','matched_entrants','matched_total','omitted_cases','M']):
                lo,hi = np.quantile(samples[:,col],[.025,.975])
                uncertainty.append(dict(rec, metric=label, estimate=vals[col], draws=B,
                                         low=round(lo,3),high=round(hi,3)))
    require(len(rows) == 560 and len(matched) == 48 and len(locked) == 112
            and len(uncertainty) == 80 and status["current_matches"] == 168, "count")
    cols = ("pop spec cv seats pct replacements L_hits LW_hits LW_retained LW_in LW_out "
            "LW_net W_hits W_retained W_in W_out W_net LW_minus_W common_omissions")
    for records in (rows, uncertainty, locked):
        records.sort(key=lambda v: (v['seed'], v['pop'], v['spec'], v['cv']))
    status['draws'] = B
    return {"matched.csv": pd.DataFrame(matched, columns=cols.split()).to_csv(index=False),
            "policies.csv": encode(rows), "intervals.csv": encode(uncertainty),
            "commitments.csv": encode(locked)}


if __name__ == "__main__":
    s = dict(
        success=False,
        same_data=False,
        current_matches=0,
        stage="input",
        sklearn=e.sklearn.__version__,
    )
    try:
        tables = main(s)
        s.update(success=True, stage="done")
    except Exception as err:
        s["error"] = type(err).__name__
        if e.re.fullmatch("[a-z_]{1,50}", str(err)):
            s["reason"] = str(err)
        print(
            "Check input and package versions. Stage:", s["stage"], s.get("reason", s["error"])
        )
    folder = study.save_results("turnover", s, tables if s["success"] else {})
    print(folder.name)
    sys.exit(int(not s["success"]))
