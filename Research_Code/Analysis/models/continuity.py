"""Verify observed three-list intersections and baseline omissions."""

import study
import engine as e, rankings as r
from engine import np, pd, root, require, Path, sys, json, hashlib


def summarise(y, m):
    a, b, c = [m[z] & (y == 1) for z in ("L", "LW", "W")]
    n = lambda mask: int(mask.sum())
    t = n(a & b & c)
    q = n(a & ~b & ~c)
    assert q == n(a) - n(a & b) - n(a & c) + t
    return dict(l=n(a), x=n(b), y=n(c), u=n(a & b), v=n(a & c), w=n(b & c), triple=t, L_only=q)


def analyse(a, check=True):
    ref = pd.read_csv(study.OUTPUT / "continuity_bounds.csv").set_index(["pop", "spec", "cv"])
    perf = (
        pd.read_csv(study.OUTPUT / "models/rankings/performance.csv")
        .query("seed==0")
        .set_index(["pop", "spec", "cv", "source"])
    )
    rows = []
    matched = 0
    for pop, d in [("all", a), ("refit", a[~a.leave])]:
        d = d.sort_index()
        y = d.event.to_numpy(int)
        g = d.index.to_numpy()
        require(d.index.is_unique, "index")
        for cv, cls in [("G", r.GroupKFold), ("S", r.StratifiedGroupKFold)]:
            fs = list(cls(5).split(d, y, g))
            require(
                np.array_equal(np.sort(np.concatenate([j for i, j in fs])), np.arange(len(y))),
                "folds",
            )
            for s, base in r.specs.items():
                print(pop, s, cv, flush=True)
                key = (pop, s, cv)
                expected = ref.loc[key]
                m = {}
                for tag, extra in r.plan(d).items():
                    fields = base + extra
                    require(
                        not set(fields)
                        & {
                            e.uid,
                            "event",
                            "PT",
                            "leave",
                            e.pending,
                            "abandono_hash",
                            "dedicacion",
                        },
                        "fields",
                    )
                    p = e.predict(d[fields], y, g, folds=fs)
                    mask, v = r.select(y, np.zeros(len(y), bool), p, 10)
                    m[tag] = mask
                    if check:
                        require(
                            abs(r.roc_auc_score(y, p) - perf.loc[key + (tag,), "auc"]) <= 1e-8,
                            "auc",
                        )
                        require(
                            int(v["hits"]) == expected[dict(L="l", LW="x", W="y")[tag]], "hits"
                        )
                        matched += 1
                b = summarise(y, m)
                if check:
                    require(
                        all(b[k] == expected[k] for k in "lxyuvw")
                        and y.sum() == expected.events,
                        "margins",
                    )
                    require(expected.min_L_only <= b["L_only"] <= expected.max_L_only, "bounds")
                rows.append(dict(pop=pop, spec=s, cv=cv, **b))
    require(len(rows) == 16 and (not check or matched == 48), "grid")
    return {"continuity": rows}, matched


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
        "continuity",
        status,
        {k + ".csv": pd.DataFrame(v).to_csv(index=False) for k, v in tables.items()},
    )
    print(target.name)
    return int(not status["success"])


if __name__ == "__main__":
    sys.exit(main())
