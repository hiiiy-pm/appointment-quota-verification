"""Sensitivity to allocation rules and the inclusion of coverage measures."""

import study
import engine as e, rankings as r
from engine import np, pd, root, require, Path, sys, json, hashlib


def allocate(y, p, blocks, k):
    sizes = np.array(list(map(len, blocks)))
    counts = k * sizes // len(y)
    for b in np.argsort(-(k * sizes % len(y)), kind="stable")[: int(k - counts.sum())]:
        counts[b] += 1
    m = np.zeros(len(y), bool)
    lo = hi = 0
    for j, t in zip(blocks, counts):
        if not t:
            continue
        ix = np.sort(j)
        chosen = ix[np.argsort(-p[ix], kind="stable")[:t]]
        m[chosen] = True
        cut = p[chosen[-1]]
        high = ix[p[ix] > cut]
        tied = ix[p[ix] == cut]
        take = t - len(high)
        lo += y[high].sum() + max(0, take - (y[tied] == 0).sum())
        hi += y[high].sum() + min(take, y[tied].sum())
    hits = int(y[m].sum())
    require(m.sum() == k and lo <= hits <= hi, "seats")
    return m, dict(hits=hits, lo=int(lo), hi=int(hi))


def analyse(d, check=True):
    d = d.sort_index()
    require(d.index.is_unique, "keys")
    y = d.event.to_numpy(int)
    g = d.index.to_numpy()
    n = len(y)
    k = (n + 9) // 10
    ref = (
        pd.read_csv(study.RESULTS / "main/lists.csv")
        .query("pop=='all' and seed==0 and q==10")
        .set_index(["spec", "cv", "source"])
    )
    perf = (
        pd.read_csv(study.RESULTS / "main/performance.csv")
        .query("pop=='all' and seed==0")
        .set_index(["spec", "cv", "source"])
    )
    results = []
    pairs = []
    matched = 0
    for s, cv in [("V10", "G"), ("T10", "S"), ("V26", "G"), ("T26", "S")]:
        print(s, cv, flush=True)
        fs = list((r.GroupKFold if cv == "G" else r.StratifiedGroupKFold)(5).split(d, y, g))
        blocks = [j for i, j in fs]
        require(
            np.array_equal(np.sort(np.concatenate(blocks)), np.arange(n))
            and all(not set(i) & set(j) for i, j in fs),
            "split",
        )
        cache = {}
        original = {}
        for mode in (["original", "omit_coverage"] if s.endswith("10") else ["original"]):
            scores = {}
            for tag, extra in r.plan(d).items():
                fields = r.specs[s] + extra
                if mode != "original":
                    fields = [f for f in fields if not f.endswith("_coverage")]
                    require(
                        len(fields) == 10 + dict(L=40, W=5, LW=45)[tag]
                        and not set(fields) & set(e.load),
                        "coverage",
                    )
                require(
                    not set(fields)
                    & {e.uid, "event", "PT", "leave", e.pending, "abandono_hash", "dedicacion"},
                    "fields",
                )
                key = tuple(fields)
                if key not in cache:
                    cache[key] = e.predict(d[fields], y, g, folds=fs)
                scores[tag] = cache[key]
            for policy, parts in [("pooled", [np.arange(n)]), ("within_fold", blocks)]:
                info = dict(
                    spec=s, cv=cv, mode=mode, policy=policy, n=n, cases=int(y.sum()), seats=k
                )
                masks = {}
                for tag, p in scores.items():
                    m, v = allocate(y, p, parts, k)
                    masks[tag] = m
                    auc = r.roc_auc_score(y, p)
                    if mode == "original" and policy == "pooled":
                        original[tag] = m
                        if check:
                            idx = (s, cv, tag)
                            require(
                                v["hits"] == ref.loc[idx, "hits"]
                                and abs(auc - perf.loc[idx, "auc"]) <= 1e-8,
                                "reference_drift",
                            )
                            matched += 1
                    results.append(
                        dict(
                            **info,
                            source=tag,
                            pooled_auc=auc,
                            changed_places=int((m & ~original[tag]).sum()),
                            **v
                        )
                    )
                for u, v in [("LW", "W"), ("LW", "L"), ("W", "L")]:
                    i, j = masks[u], masks[v]
                    a, b = int(y[i & ~j].sum()), int(y[j & ~i].sum())
                    require(a - b == y[i].sum() - y[j].sum(), "net")
                    pairs.append(
                        dict(
                            **info,
                            contrast=u + "-" + v,
                            shared=int((i & j).sum()),
                            each_only=int((i & ~j).sum()),
                            first_only_cases=a,
                            second_only_cases=b,
                            net=a - b,
                            exclusive_cases=a + b
                        )
                    )
    require(len(results) == len(pairs) == 36 and (not check or matched == 12), "grid")
    return dict(metrics=results, contrasts=pairs), matched


def main():
    status = dict(
        success=False,
        sklearn=e.sklearn.__version__,
        python=e.platform.python_version(),
        pandas=pd.__version__,
        numpy=np.__version__,
        scipy=r.scipy.__version__,
    )
    tables = {}
    try:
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
        src = e.source(study.inputs())
        a, c = [e.read(y, src[y]) for y in (2021, 2022)]
        require(
            all(
                e.state[y + "_sha256"] == h
                for y, h in json.loads((root / "hashes.json").read_text()).items()
            ),
            "input_hash",
        )
        e.prepare(a, c)
        require(
            e.state["leave_match"]
            and not e.state.get("conflicts")
            and not e.state["2021_missing"]
            and not e.state["2022_missing"],
            "inputs",
        )
        status.update(same_data=True, checks=e.state["checks"])
        tables, status["current_matches"] = analyse(a)
        status["success"] = True
    except Exception as err:
        status.update(
            error=type(err).__name__,
            lines=[f.lineno for f in e.traceback.extract_tb(err.__traceback__)],
        )
        print("Check input directory and package versions.", type(err).__name__)
    target = study.save_results(
        "sensitivity",
        status,
        {k + ".csv": pd.DataFrame(v).to_csv(index=False) for k, v in tables.items()},
    )
    print(target.name)
    return int(not status["success"])


if __name__ == "__main__":
    sys.exit(main())
