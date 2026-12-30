"""Student-grouped rankings and historical booking rules."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from features import ROOT, SETTINGS, build
from estimation import crossfit, est, point, stats

sys.path[:0] = [str(ROOT / folder) for folder in ("models", "validation")]
import engine
import policy

OUTPUT = ROOT / "output" / "historical"
REFERENCE = Path(__file__).parent / "observed"
SEED = 20261217
B = 1000


def split(keys):
    return list(GroupKFold(5).split(keys, groups=keys))


def align(x, current, columns, folds):
    pos = pd.Index(x.dni_hash).get_indexer(current.index)
    assert (
        (pos >= 0).all()
        and len(pos) == len(x)
        and current.index.is_monotonic_increasing
    )
    old = x.iloc[pos]
    assert np.array_equal(old.outcome.astype(int), current.event)
    for (_, test), (_, other) in zip(folds, split(current.index), strict=True):
        assert set(pos[other]) == set(test)
    for c in columns:
        key = "courses" if c == "n_courses" else c
        a = old[c].to_numpy()
        if c in engine.flags:
            assert old[c].nunique() == 1
            a = np.where(pd.isna(a), np.nan, 0)
        np.testing.assert_allclose(
            a.astype(float), current[key].to_numpy(float), rtol=0, atol=1e-8
        )
    return pos


def shortlist(scores, k):
    selected = np.zeros(len(scores), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:k]] = True
    return selected


def check_registers(y, orders):
    """Build both registers directly and compare entrant counts with the grid calculation."""
    n = len(y)
    k = (n + 9) // 10
    f0 = (5 * n + 99) // 100
    z = orders[0]
    initial = set(z[:k])
    first = set(z[:f0])

    def complete(proposal, booked):
        selected = set(booked)
        for person in proposal:
            if len(selected) == k:
                break
            selected.add(person)
        assert len(selected) == k and booked <= selected
        return selected

    for tag, proposal in zip(("LW", "W"), orders[1:], strict=True):
        chosen = complete(proposal, first)
        early = [u for u in z[f0:k] if u in chosen]
        late = [u for u in z[f0:k] if u not in chosen]
        limit = len(chosen - initial)
        for level in (6, 7, 8):
            size = (level * n + 99) // 100
            priority = set(z[:size])
            other = first | set((early + late)[: size - f0])
            assert len(priority) == len(other) == size and first <= other <= initial
            a = len(complete(proposal, priority) - initial)
            b = len(complete(proposal, other) - initial)
            assert a == policy.assess(y, orders, 10, level)["free_" + tag + "_changes"]
            assert a <= b == min(limit, k - size)


def allocation(pop, spec, y, pos, scores, paired, results):
    n = len(y)
    k = (n + 9) // 10
    orders = policy.rank([scores[c] for c in ["L", "LW", "W"]])
    check_registers(y, orders)
    for q in (5, 10, 15, 20):
        for f in range(min(q, 10) + 1):
            results["grid"].append(
                dict(
                    pop=pop,
                    spec=spec,
                    cv="G",
                    q=q,
                    f=f,
                    **policy.assess(y, orders, q, f),
                )
            )
    for tag in ("L", "LW", "W"):
        p = scores[tag]
        selected = shortlist(p, k)
        cutoff = p[selected].min()
        auc = float(paired["R" + tag][0, 0])
        assert abs(auc - roc_auc_score(y, p)) < 1e-12
        results["models"].append(
            dict(
                pop=pop,
                spec=spec,
                source=tag,
                n=n,
                seats=k,
                hits=int(y[selected].sum()),
                auc=auc,
                tie_size=int((p == cutoff).sum()),
                tie_seats=int((p[selected] == cutoff).sum()),
                key_hits=int(y[pos][shortlist(p[pos], k)].sum()),
            )
        )
        if tag == "W":
            continue
        for percent in (10, 20):
            seats = (n * percent + 99) // 100
            z = shortlist(p, seats)
            measures = {"recall" + str(percent): y[z].sum() / y.sum()}
            if percent == 10:
                measures.update(AUC=auc, PRAUC=average_precision_score(y, p))
            for metric, value in measures.items():
                results["metrics"].append(
                    dict(pop=pop, spec=spec, source=tag, metric=metric, value=value)
                )
            if tag == "LW":
                original = shortlist(scores["L"], seats)
                results["lists"].append(
                    dict(
                        pop=pop,
                        spec=spec,
                        capacity=percent / 100,
                        seats=seats,
                        replaced=int((z & ~original).sum()),
                        gain=int(y[z].sum() - y[original].sum()),
                    )
                )


def refit():
    src = engine.source(ROOT / "data")
    current, later = [engine.read(y, src[y]) for y in (2021, 2022)]
    engine.prepare(current, later)
    del later
    df, reg, lms, wifi = build()
    results = {key: [] for key in ("models", "lists", "metrics", "grid")}
    report = dict(
        seed=SEED,
        resamples=B,
        interpretation="Exploratory. Conditional on OOF scores. Same resampled students for all models per risk set. Ties by source order. Values = point, 2.5%, 97.5%.",
    )
    for subset, pop in [("all", "all"), ("exclude_date", "refit")]:
        x = (df if pop == "all" else df.loc[~df.exclude]).reset_index(drop=True)
        sample = (current if pop == "all" else current.loc[~current.leave]).sort_index()
        y = x.outcome.to_numpy().astype(int)
        pt = x.dedicacion.eq("TP").to_numpy()
        assert len(x) == x.dni_hash.nunique()
        folds = split(x.dni_hash.to_numpy())
        pos = align(x, sample, reg["full"], folds)
        rng = np.random.default_rng(SEED)
        weights = np.ones((B + 1, len(x)), dtype=np.int16)
        for i in range(1, len(weights)):
            weights[i] = np.bincount(
                rng.integers(len(x), size=len(x)), minlength=len(x)
            )
        out = {
            "n": len(x),
            "events": int(y.sum()),
            "scores": {},
            "delta": {},
            "absence": {},
        }
        report[subset] = out
        for name, miss in [
            ("lms", x.pft_days_logged_sum.fillna(0).eq(0).to_numpy()),
            ("wifi", x.n_wifi_days_missing_months.eq(4).to_numpy()),
        ]:
            for grp, group in [("PT", pt), ("FT", ~pt)]:
                a = group & miss
                b = group & ~miss
                out["absence"][name + "_" + grp] = {
                    "missing": [int(y[a].sum()), int(a.sum())],
                    "present": [int(y[b].sum()), int(b.sum())],
                    "RD": float(y[a].mean() - y[b].mean()),
                }
        allres = {}
        predictions = {}
        for baseline, reglist in reg.items():
            values = {}
            predictions[SETTINGS[baseline]] = {}
            for tag, extra in [
                ("R", []),
                ("RL", lms),
                ("RW", wifi),
                ("RLW", lms + wifi),
            ]:
                cols = reglist + extra
                for train, _ in folds:
                    assert set(
                        c for c in cols if x.loc[train, c].nunique() <= 1
                    ) == set(engine.flags)
                score = crossfit(x, y, cols, folds)
                assert np.isfinite(score).all()
                if tag != "R":
                    predictions[SETTINGS[baseline]][tag[1:]] = score
                metrics = np.asarray(stats(y, score, weights))
                values[tag] = metrics
                info = point(y, score, pt)
                info.update(auc=float(metrics[0, 0]), recall=float(metrics[1, 0]))
                out["scores"][baseline + "_" + tag] = info
                print(subset, baseline, tag, info["auc"], info["hits"], flush=True)
            allres[baseline] = values
            for new, old in [
                ("RL", "R"),
                ("RW", "R"),
                ("RLW", "RL"),
                ("RLW", "RW"),
                ("RL", "RW"),
            ]:
                delta = values[new] - values[old]
                out["delta"][baseline + "_" + new + "-" + old] = {
                    "auc": est(delta[0]),
                    "recall10": est(delta[1]),
                }
        delta = (allres["conservative"]["RLW"] - allres["conservative"]["RL"]) - (
            allres["full"]["RLW"] - allres["full"]["RL"]
        )
        out["delta"]["wifi_increment_conservative_minus_full"] = {
            "auc": est(delta[0]),
            "recall10": est(delta[1]),
        }
        for baseline in sorted(SETTINGS, key=SETTINGS.get):
            spec = SETTINGS[baseline]
            allocation(pop, spec, y, pos, predictions[spec], allres[baseline], results)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        pd.DataFrame(rows).to_csv(OUTPUT / (name + ".csv"), index=False)
    name = "paired_audit.json"
    (OUTPUT / name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    if report != json.loads((REFERENCE / name).read_text(encoding="utf8")):
        raise ValueError(
            "The paired resampling results differ from the archived estimates."
        )


if __name__ == "__main__":
    refit()
