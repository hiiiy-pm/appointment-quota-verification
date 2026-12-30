"""Stress test using monthly features with and without registration and shared random orders for ties."""
import study
import rankings as r
from rankings import e, np, pd, json, root, require
from transfer import allocation

DRAWS = 200


def main():
    src = e.source(study.inputs())
    a, c = (e.read(year, src[year]) for year in (2021, 2022))
    checks = json.loads((root / "hashes.json").read_text())
    require(all(e.state[t+"_sha256"] == h for t, h in checks.items()), "data")
    e.prepare(a, c)
    require(e.state["leave_match"] and not e.state.get("conflicts"), "cohort")
    tables, ties = [], []
    rng = np.random.default_rng(8221)
    for pop, d in [("all", a), ("refit", a[~a.leave])]:
        d = d.sort_index()
        y = d.event.to_numpy(dtype=int)
        g = d.index.to_numpy()
        for cv in ("G", "S"):
            print(pop, cv, flush=True)
            splitter = r.GroupKFold if cv == "G" else r.StratifiedGroupKFold
            fs = list(splitter(5).split(d, y, g))
            for reg in ("none", "T10"):
                scores = {}
                for tag, block in r.plan(d).items():
                    cols = [v for v in block if not v.endswith("_coverage")]
                    require(len(cols) == {"L":40, "W":5, "LW":45}[tag]
                            and all(v.startswith(("l_", "w_")) for v in cols), "fields")
                    x = cols if reg == "none" else r.specs[reg] + cols
                    scores[tag] = e.predict(d[x], y, g, folds=fs)
                tables.extend(dict(registration=reg, **row) for row in allocation(y, scores, cv, pop))
                # Applying one permutation to all scores gives the same tie priority to each person.
                for draw in range(DRAWS):
                    order = rng.permutation(len(y))
                    vals = allocation(y[order], {k: v[order] for k, v in scores.items()}, cv, pop)
                    for row in vals:
                        ties.append(dict(registration=reg, sample=pop, spec=cv, rule=row["rule"], draw=draw,
                                         entrants=row["W_minus_LW_in"], total=row["W_minus_LW_hits"],
                                         omitted=row["jointly_omitted_students"]))
    require(len(tables) == 16 and len(ties) == 16*DRAWS, "rows")
    ranges = []
    for keys, group in pd.DataFrame(ties).groupby(["registration", "sample", "spec", "rule"]):
        v = dict(zip(["registration", "sample", "spec", "rule"], keys))
        for name in ("entrants", "total", "omitted"):
            x = group[name]
            v[name+"_min"], v[name+"_max"] = int(x.min()), int(x.max())
            v[name+"_positive"] = int((x > 0).sum())
        ranges.append(v)
    study.save_results("monthly", dict(success=True, same_data=True, draws=DRAWS),
                       {"membership.csv": pd.DataFrame(tables).to_csv(index=False),
                        "ties.csv": pd.DataFrame(ranges).to_csv(index=False)})


if __name__ == "__main__":
    main()
