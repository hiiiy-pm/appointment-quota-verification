"""Student-level rankings, resampling and aggregate comparisons."""

import study
import engine as e
from engine import np, pd, require, root, state, Path, hashlib, os, sys, json
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from itertools import combinations
from collections import defaultdict
import scipy, traceback, time

N = 10
B = 2000
Q = (5, 10, 15, 20, 25, 30)
R = defaultdict(list)
specs = {"V10": e.core[2:] + e.flags, "T10": e.core}
specs.update({k[0] + "26": v + e.load for k, v in list(specs.items())})


def plan(d):
    L = [c for c in d if c.startswith("l_")]
    W = [c for c in d if c.startswith("w_")]
    require((len(L), len(W)) == (48, 5), "digital_count")
    return dict(L=L, W=W, LW=L + W)


def select(y, g, p, q):
    k = (len(y) * q + 99) // 100
    ix = np.argsort(-p, kind="stable")
    z = np.zeros(len(y), bool)
    z[ix[:k]] = True
    t = p[ix[k - 1]]
    tie = p == t
    high = p > t
    take = k - high.sum()
    certain = y[high].sum()
    lo = certain + max(0, take - (y[tie] == 0).sum())
    hi = certain + min(take, y[tie].sum())
    hits = y[z].sum()
    require(lo <= hits <= hi and z.sum() == k, "cutoff")
    return z, dict(
        seats=k,
        hits=hits,
        lo=lo,
        hi=hi,
        tie_size=tie.sum(),
        taken=take,
        pt_hits=y[z & g].sum(),
        pt_fp=(1 - y[z & g]).sum(),
        pt_seats=g[z].sum(),
    )


def preds(d, y, cols, folds, key, cache):
    f = cache / (key + ".npy")
    require(
        len(set(cols)) == len(cols)
        and not set(cols) & {"PT", "event", "dedicacion", "leave", e.pending, e.uid},
        "features",
    )
    if f.exists():
        p = np.load(f, allow_pickle=False)
        state["reused"] += 1
    else:
        p = e.predict(d[cols], y, d.index.to_numpy(), folds=folds)
        with f.with_suffix(".tmp").open("wb") as h:
            np.save(h, p, allow_pickle=False)
        os.replace(f.with_suffix(".tmp"), f)
    require(
        p.shape == y.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1,
        "pred_invalid",
    )
    return p


def bootstrap(y, P):
    # Same empirical draws for every model. Rerank by score then canonical student order.
    rng = np.random.default_rng(6172026)
    n = len(y)
    k = (10 * n + 99) // 100
    orders = {key: np.argsort(-p, kind="stable") for key, p in P.items()}
    res = {key: np.empty((B + 1, 2)) for key in P}
    # Presort scores. Weighted positive/negative pairs with half credit for ties.
    for key, ix in orders.items():
        s = P[key][ix]
        a = y[ix]
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        rng = np.random.default_rng(6172026)
        for b in range(B + 1):
            w = (
                np.ones(n, dtype=int)
                if b == 0
                else np.bincount(rng.integers(n, size=n), minlength=n)[ix]
            )
            row = w * a
            pos = np.add.reduceat(row, starts)
            neg = np.add.reduceat(w, starts) - pos
            u = (pos.cumsum() - 0.5 * pos) @ neg / (float(pos.sum()) * neg.sum())
            cum = w.cumsum()
            j = cum.searchsorted(k)
            hit = row[: j + 1].sum() - (cum[j] - k) * a[j]
            res[key][b] = u, hit / pos.sum()
        require(abs(res[key][0, 0] - roc_auc_score(y, P[key])) < 1e-10, "bootstrap_auc")
        require(abs(res[key][0, 1] - a[:k].sum() / y.sum()) < 1e-10, "bootstrap_recall")
    return res


def contrasts(pop, y, P):
    T = bootstrap(y, P)

    def emit(test, v):
        for j, name in enumerate(["auc", "recall10"]):
            lo, hi = np.quantile(v[1:, j], [0.025, 0.975])
            R["paired"].append(
                dict(pop=pop, contrast=test, metric=name, point=v[0, j], low=lo, high=hi)
            )

    for cv in "GS":

        def diff(s):
            return T[s, cv, "LW"] - T[s, cv, "L"]

        for s in specs:
            emit(s + "_" + cv + "_LW-L", diff(s))
            emit(s + "_" + cv + "_W-L", T[s, cv, "W"] - T[s, cv, "L"])
        for f in "VT":
            emit(cv + "_" + f + "_10minus26", diff(f + "10") - diff(f + "26"))
        for m in ["10", "26"]:
            emit(cv + "_" + m + "_VminusT", diff("V" + m) - diff("T" + m))
    for s in specs:

        def effect(cv):
            return T[s, cv, "LW"] - T[s, cv, "L"]

        emit(s + "_SminusG", effect("S") - effect("G"))
    for m in ["10", "26"]:

        def gap(cv):
            return sum(
                sign * (T[f + m, cv, "LW"] - T[f + m, cv, "L"])
                for f, sign in [("V", 1), ("T", -1)]
            )

        emit(m + "_interaction_SminusG_VminusT", gap("S") - gap("G"))


def run_pop(d, pop, cache):
    d = d.sort_index()
    require(d.index.is_unique, "student_key")
    y = d.event.to_numpy(dtype=int)
    g = d.PT.to_numpy() == 1
    n = len(y)
    groups = d.index.to_numpy()
    extra = plan(d)
    P = {}
    base = defaultdict(list)
    for seed in range(N + 1):
        for cv in "GS":
            model = GroupKFold if cv == "G" else StratifiedGroupKFold
            fs = list(
                model(5, shuffle=bool(seed), random_state=seed or None).split(d, y, groups)
            )
            require(
                np.array_equal(np.sort(np.concatenate([j for i, j in fs])), np.arange(n)),
                "fold_count",
            )
            for fold, (i, j) in enumerate(fs):
                require(
                    not set(i) & set(j) and len(i) + len(j) == n and len(np.unique(y[i])) == 2,
                    "fold",
                )
                R["folds"].append(
                    dict(
                        pop=pop,
                        cv=cv,
                        seed=seed,
                        fold=fold,
                        n=len(j),
                        events=y[j].sum(),
                        pt=g[j].sum(),
                    )
                )
            for s, reg in specs.items():
                if seed and (s, cv) not in [("V10", "G"), ("T10", "S")]:
                    continue
                key = f"{pop}_{s}_{cv}_{seed}"
                state["stage"] = key
                print(key, flush=True)
                meta = dict(pop=pop, spec=s, cv=cv, seed=seed)
                masks = {}
                vals = {}
                auc = {}
                for tag, cols in extra.items():
                    p = preds(d, y, reg + cols, fs, key + tag, cache)
                    if not seed:
                        P[s, cv, tag] = p
                    auc[tag] = roc_auc_score(y, p)
                    R["performance"].append(
                        dict(
                            **meta,
                            source=tag,
                            n=n,
                            events=y.sum(),
                            pt=g.sum(),
                            pt_events=y[g].sum(),
                            auc=auc[tag],
                            ap=average_precision_score(y, p),
                            brier=np.mean((p - y) ** 2),
                        )
                    )
                    for q in Q:
                        z, v = select(y, g, p, q)
                        masks[tag, q] = z
                        vals[tag, q] = v
                        R["lists"].append(dict(**meta, source=tag, q=q, **v))
                        if seed and tag == "L":
                            base[s, cv, q].append(z)
                for q in Q:
                    for tag in ["W", "LW"]:
                        a, b = vals["L", q], vals[tag, q]
                        u, v = masks["L", q], masks[tag, q]
                        R["comparisons"].append(
                            dict(
                                **meta,
                                q=q,
                                change=tag + "-L",
                                delta_auc=auc[tag] - auc["L"],
                                net=b["hits"] - a["hits"],
                                min_net=b["lo"] - a["hi"],
                                max_net=b["hi"] - a["lo"],
                                turnover=(v & ~u).sum() / b["seats"],
                                pt_net=b["pt_hits"] - a["pt_hits"],
                                pt_fp_change=b["pt_fp"] - a["pt_fp"],
                            )
                        )
    for (s, cv, q), lists in base.items():
        for (i, u), (j, v) in combinations(enumerate(lists, 1), 2):
            R["pairs"].append(
                dict(pop=pop, spec=s, cv=cv, q=q, i=i, j=j, churn=(v & ~u).sum() / u.sum())
            )
    state["stage"] = "paired_" + pop
    print("Paired bootstrap", pop, B, flush=True)
    contrasts(pop, y, P)


def summary():
    a = pd.DataFrame(R["comparisons"])
    b = pd.DataFrame(R["pairs"])
    for key, d in a[a.seed > 0].groupby(["pop", "spec", "cv", "q", "change"]):
        pop, s, cv, q, tag = key
        t = b[(b["pop"] == pop) & (b.spec == s) & (b.cv == cv) & (b.q == q)].churn
        require(len(t) == N * (N - 1) // 2 and len(d) == N, "repeats")
        R["stability"].append(
            dict(
                pop=pop,
                spec=s,
                cv=cv,
                q=q,
                change=tag,
                baseline_pair_mean=t.mean(),
                pair_min=t.min(),
                pair_max=t.max(),
                change_mean=d.turnover.mean(),
                change_min=d.turnover.min(),
                change_max=d.turnover.max(),
                net_mean=d.net.mean(),
                net_min=d.net.min(),
                net_max=d.net.max(),
                positive=int((d.net > 0).sum()),
                worst_tie_net=d.min_net.min(),
                auc_mean=d.delta_auc.mean(),
                auc_positive=int((d.delta_auc > 0).sum()),
            )
        )
    total = 2 * (8 + 2 * N) * 3
    for k, count in dict(
        performance=total,
        lists=total * 6,
        comparisons=total * 4,
        paired=120,
        stability=48,
        folds=20 * (N + 1),
        pairs=24 * N * (N - 1) // 2,
    ).items():
        require(len(R[k]) == count, "count_" + k)
        require(not pd.DataFrame(R[k]).isna().any().any(), "missing_" + k)


def export():
    ok = state["success"]
    safe = "python sklearn pandas numpy scipy success checks stage warnings reused same_data leave_counts location error source_hash date_format conflicts draws repeats".split()
    keys = (
        "folds performance lists comparisons pairs stability paired fields".split()
    )
    tables = {k + ".csv": pd.DataFrame(R[k]).to_csv(index=False) for k in keys} if ok else {}
    name = study.save_results("rankings", {k: state[k] for k in safe if k in state}, tables)
    print(name.name, flush=True)
    return name


def main():
    start = time.time()
    state.update(reused=0, scipy=scipy.__version__, draws=B, repeats=N)
    try:
        src = e.source(study.inputs())
        a, c = [e.read(y, src[y]) for y in (2021, 2022)]
        e.prepare(a, c)
        require(
            state["leave_match"]
            and not state.get("conflicts")
            and not state["2021_missing"]
            and not state["2022_missing"],
            "cohort_or_fields",
        )
        require(
            a.loc[a.PT == 1, "event"].sum() == 166
            and a.loc[(a.PT == 1) & ~a.leave, "event"].sum() == 74,
            "pt_events",
        )
        require(all(a[x].nunique() > 0 for x in e.flags), "flags_empty")
        hashes = json.loads((root / "hashes.json").read_text())
        state["same_data"] = all(state[y + "_sha256"] == h for y, h in hashes.items())
        if not state["same_data"]:
            state["warnings"].append("different_source_bytes")
        state["source_hash"] = hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(e.__file__).read_bytes()
            + (root / "linear.py").read_bytes()
        ).hexdigest()
        token = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:24]
        cache = study.CACHE / "rankings" / token
        cache.parent.mkdir(exist_ok=True, parents=True)
        prefit = study.CACHE / "folds"
        if prefit.is_dir():
            assert len(list(prefit.glob("*.npy"))) == 2*(2*len(specs)+2*N)*len(plan(a))
            prefit.rename(cache)
        else:
            cache.mkdir(exist_ok=True, parents=True)
        for s, cols in {**specs, **plan(a)}.items():
            for x in cols:
                R["fields"].append(
                    dict(
                        block=s,
                        field=x,
                        n_present=int(a[x].notna().sum()),
                        levels=int(a[x].nunique()),
                    )
                )
        run_pop(a, "all", cache)
        run_pop(a[~a.leave], "refit", cache)
        state["stage"] = "validate"
        summary()
        state.update(success=True, stage="done")
        print("Validated ranking tables. Reused predictions:", state["reused"])
    except Exception as exc:
        state["location"] = [
            (Path(x.filename).name, x.lineno)
            for x in traceback.extract_tb(exc.__traceback__)
            if x.filename.endswith(("engine.py", "rankings.py"))
        ]
        state["error"] = type(exc).__name__
        if type(exc) == ValueError and e.re.fullmatch("[a-zA-Z_0-9]{1,64}", str(exc)):
            state["error"] = str(exc)
        print("Stopped:", state["stage"], state["error"])
        traceback.print_exc()
    export()
    print("Minutes", round((time.time() - start) / 60, 1))
    return int(not state["success"])


if __name__ == "__main__":
    sys.exit(main())
