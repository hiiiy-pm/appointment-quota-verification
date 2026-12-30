"""Programme holdout and prediction for students new to the second annual file."""

import study
from turnover import choose
import engine as e, rankings as r
from engine import np, pd, root, require, io, sys, json, zipfile, hashlib, Path
from sklearn.model_selection import GroupKFold
import time, traceback

def labels(src, d, n):
    f, m = src
    if m:
        with zipfile.ZipFile(f) as z:
            raw = z.read(m)
    else:
        raw = f.read_bytes()
    sep = max([",", ";", "\t", "|"], key=raw.splitlines()[0].decode("utf-8-sig").count)
    key = "abandono_hash"
    v = pd.read_csv(
        io.BytesIO(raw),
        encoding="utf-8-sig",
        sep=sep,
        dtype=str,
        usecols=lambda x: e.clean(x) in (e.uid, key),
    )
    v.columns = [e.clean(x) for x in v]
    v = v.apply(lambda x: x.str.strip())
    g = v.groupby(e.uid)[key]
    require(
        not v.isna().any().any() and g.nunique().eq(1).all() and set(v[key]) == {"A", "B"},
        "labels",
    )
    a = g.first().reindex(d.index)
    require(not a.isna().any() and a.eq("A").sum() == n, "label_counts")
    return a.eq("A").astype(int).to_numpy()


def cols(d, s, t):
    base = r.specs[s]
    out = base + r.plan(d)[t]
    require(
        len(set(out)) == len(out)
        and not set(out)
        & {e.uid, "event", "PT", "leave", e.pending, "abandono_hash", "dedicacion"},
        "leakage",
    )
    return out


def fit(x, y, z):
    use = list(x.columns)
    a, b = x[use].copy(), z[use].copy()
    require(not len(a.index.intersection(b.index)), "overlap")
    for k in use:
        if k in ("tit_hash", "campus_hash") or isinstance(a[k].dtype, pd.CategoricalDtype):
            a[k] = a[k].astype("category").cat.remove_unused_categories()
            b[k] = pd.Categorical(b[k], categories=a[k].cat.categories)
    h = e.HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        early_stopping=False,
        categorical_features="from_dtype",
        random_state=2026,
    )
    return h.fit(a, y).predict_proba(b)[:, 1]


def folds(d):
    groups = d.tit_hash
    require(not pd.isna(groups).any(), "group_missing")
    g = np.asarray(groups)
    fs = list(GroupKFold(5).split(d, groups=g))
    require(
        all(not set(g[i]) & set(g[j]) for i, j in fs)
        and np.array_equal(np.sort(np.concatenate([j for i, j in fs])), np.arange(len(d))),
        "groups",
    )
    return fs


def measures(y, p):
    require(np.isfinite(p).all() and len(p) == len(y), "score")
    m, v = r.select(y, np.zeros(len(y), bool), p, 10)
    return m, dict(
        n=len(y),
        cases=int(y.sum()),
        auc=r.roc_auc_score(y, p),
        ap=r.average_precision_score(y, p),
        **{k: int(v[k]) for k in ["seats", "hits", "lo", "hi"]}
    )


def evaluate(y, P, s):
    stats = []
    pairs = []
    m = {}
    for t, p in P.items():
        m[t], a = measures(y, p)
        stats.append(dict(spec=s, source=t, **a))
    for u, v in [("LW", "L"), ("W", "L"), ("LW", "W")]:
        i = m[u] & ~m[v]
        j = m[v] & ~m[u]
        a, b = int(y[i].sum()), int(y[j].sum())
        require(i.sum() == j.sum() and a - b == y[m[u]].sum() - y[m[v]].sum(), "closure")
        pairs.append(
            dict(
                spec=s,
                contrast=u + "-" + v,
                shared=int((m[u] & m[v]).sum()),
                each_only=int(i.sum()),
                first_only_cases=a,
                second_only_cases=b,
                net=a - b,
                exclusive_cases=a + b,
            )
        )
    return stats, pairs


def allocation(y, P, spec, sample):
    records = []
    k = (len(y)+9)//10
    l = choose(P['L'],k)
    sizes = [int((choose(P[n],k) & ~l).sum()) for n in ('LW','W')]
    for rule, amounts in [('as_ranked',sizes),('matched_100',[min(sizes)]*2)]:
        x = dict(sample=sample,spec=spec,rule=rule,seats=k,baseline_cases=int(y[l].sum()))
        omitted=l.copy()
        for tag, size in zip(('LW','W'),amounts):
            z=choose(P[tag],k,l,size)
            omitted &= ~z
            x[tag+'_changed']=size
            x[tag+'_in']=int(y[z & ~l].sum())
            x[tag+'_out']=int(y[l & ~z].sum())
            x[tag+'_hits']=int(y[z].sum())
        x['jointly_omitted_students']=int(omitted.sum())
        x['jointly_omitted_cases']=int(y[omitted].sum())
        x['W_minus_LW_in']=x['W_in']-x['LW_in']
        x['W_minus_LW_hits']=x['W_hits']-x['LW_hits']
        assert x['W_minus_LW_hits']==x['W_minus_LW_in']-(x['W_out']-x['LW_out'])
        records.append(x)
    return records


def transfer(a, c, src, annual):
    membership = []
    stats = []
    pairs = []
    if annual:
        train = labels(src[2021], a, 1364)
        mask = ~c.index.isin(a.index)
        d = c[mask]
        y = labels(src[2022], c, 1494)[mask]
        require(len(d) == 6803 and not len(a.index.intersection(d.index)), "annual_subset")
        # Recode the V flags by presence only, independent of test-year codes.
        d = d.copy()
        for k in e.flags:
            require(a[k].dropna().eq(0).all(), "flag_encoding")
            d[k] = np.where(d[k].notna(), 0.0, np.nan)
    else:
        d = a
        y = a.event.to_numpy()
        fs = folds(d)
    require(d.index.is_monotonic_increasing and d.index.is_unique, "sort")
    for s in (list(r.specs) if annual else ["V10", "V26"]):
        print("year_label" if annual else "programme", s, flush=True)
        P = {}
        for t in ["L", "W", "LW"]:
            x = cols(a, s, t)
            P[t] = (
                fit(a[x], train, d[x]) if annual
                else e.predict(a[x], y, a.index.to_numpy(), folds=fs)
            )
        u, v = evaluate(y, P, s)
        membership.extend(allocation(y, P, s, "annual_A" if annual else "programme"))
        stats += u
        pairs += v
    return {"metrics": stats, "contrasts": pairs, "membership": membership}


def main():
    start = time.time()
    status = dict(
        success=False,
        stage="input",
        warnings=[],
        steps={},
        versions={k: e.state[k] for k in ["python", "sklearn", "pandas", "numpy"]},
    )
    status["versions"]["scipy"] = r.scipy.__version__
    status["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            root / "engine.py",
            root / "linear.py",
            root / "rankings.py",
            root / "study.py",
            root / "hashes.json",
        ]
    }
    tables = {}

    def failure(err):
        return dict(
            error=type(err).__name__,
            line=[
                f.lineno
                for f in traceback.extract_tb(err.__traceback__)
                if Path(f.filename).name in ["transfer.py", "engine.py", "rankings.py"]
            ],
        )

    try:
        src = e.source(study.inputs())
        a, c = [e.read(y, src[y]) for y in (2021, 2022)]
        status["same_data"] = all(
            e.state[y + "_sha256"] == h
            for y, h in json.loads((root / "hashes.json").read_text()).items()
        )
        require(status["same_data"], "input")
        e.prepare(a, c)
        status["checks"] = e.state["checks"]
        require(
            e.state["leave_match"]
            and not e.state.get("conflicts")
            and not e.state["2021_missing"]
            and not e.state["2022_missing"],
            "inputs",
        )
        target = a.event.to_numpy(dtype=bool)
        code = labels(src[2021], a, 1364).astype(bool)
        tab = [dict(main_case=int(i), annual_A=int(j),
                    students=int(((target == i) & (code == j)).sum()))
               for i in [True, False] for j in [True, False]]
        tables["labels.csv"] = pd.DataFrame(tab).to_csv(index=False)
        for name, fn in [
            ("programme", lambda: transfer(a, c, src, False)),
            ("annual_A", lambda: transfer(a, c, src, True)),
        ]:
            status["stage"] = name
            try:
                out = fn()
                for k, v in out.items():
                    tables[name + "_" + k + ".csv"] = pd.DataFrame(v).to_csv(index=False)
                status["steps"][name] = "done"
            except Exception as err:
                status["steps"][name] = failure(err)
        status["success"] = all(x == "done" for x in status["steps"].values())
        status["stage"] = "done" if status["success"] else "partial"
    except Exception as err:
        status["failure"] = failure(err)
    status["seconds"] = round(time.time() - start, 1)
    target = study.save_results("transfer", status, tables)
    print(target.name, status["stage"], status["warnings"])
    return int(not status["success"])


if __name__ == "__main__":
    sys.exit(main())
