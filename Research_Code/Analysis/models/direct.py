"""Paired resampling of list overlaps and staged invitations at fixed scores."""

from pathlib import Path
import sys, traceback, json, hashlib
import study
import rankings as r
from rankings import e, pd, np, require, root
from itertools import product

B = 5000
qs = np.arange(5, 31, 5)
settings = list(product(["V10", "T10", "V26", "T26"], ["G", "S"]))
S = dict(
    success=False,
    stage="input",
    draws=B,
    seed=6172026,
    loaded=0,
    fitted=0,
    matched_lists=0,
    matched_boot=0,
    matched_points=0,
)
ref = study.OUTPUT / "models/rankings"


def get(d, pop, old):
    y = d.event.to_numpy(dtype=int)
    g = d.PT.to_numpy() == 1
    l = pd.read_csv(ref / "lists.csv").set_index(["pop", "spec", "cv", "seed", "source", "q"])
    perf = pd.read_csv(ref / "performance.csv").set_index(
        ["pop", "spec", "cv", "seed", "source"]
    )
    data = {}
    for spec, cv in settings:
        folds = list(
            (r.GroupKFold if cv == "G" else r.StratifiedGroupKFold)(5).split(
                d, y, d.index.to_numpy()
            )
        )
        for tag in ["L", "W", "LW"]:
            name = f"{pop}_{spec}_{cv}_0{tag}"
            S["stage"] = name

            def valid(p):
                if p.shape != y.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                    return False
                key = pop, spec, cv, 0, tag
                v = perf.loc[key]
                if (
                    abs(r.roc_auc_score(y, p) - v.auc) > 1e-9
                    or abs(r.average_precision_score(y, p) - v.ap) > 1e-9
                    or abs(((p - y) ** 2).mean() - v.brier) > 1e-9
                ):
                    return False
                return all(
                    all(
                        getattr(l.loc[key + (q,)], k) == val
                        for k, val in r.select(y, g, p, q)[1].items()
                    )
                    for q in qs
                )

            p = None
            for folder in (old, study.CACHE / "direct"):
                if folder is None or not (folder / (name + ".npy")).is_file():
                    continue
                try:
                    temp = np.load(folder / (name + ".npy"), allow_pickle=False)
                    if valid(temp):
                        p = temp
                        S["loaded"] += 1
                        break
                except (ValueError, TypeError, OSError, EOFError):
                    pass
            if p is None:
                print("Refitting", name, flush=True)
                p = e.predict(
                    d[r.specs[spec] + r.plan(d)[tag]], y, d.index.to_numpy(), folds=folds
                )
                require(valid(p), "reference_mismatch")
                folder = study.CACHE / "direct"
                folder.mkdir(exist_ok=True, parents=True)
                np.save(folder / (name + ".npy"), p, allow_pickle=False)
                S["fitted"] += 1
            data[spec, cv, tag] = p
            S["matched_lists"] += 6
    return y, data


# The first k copies in tied ranks follow the original student key then copy index.
def top(w, ix, k):
    h = ix[: 2 * k + 32]
    c = np.cumsum(w[h])
    if c[-1] < k:
        h = ix
        c = np.cumsum(w[h])
    j = np.searchsorted(c, k)
    a = np.zeros_like(w)
    a[h[: j + 1]] = w[h[: j + 1]]
    a[h[j]] -= c[j] - k
    return a


def dist(x, y):
    return int(np.maximum(x - y, 0).sum())


def evaluate(y, w, order, k, events):
    l, u, v = [top(w, o, k) for o in order]
    a = dist(v, l)
    s = dist(u, l)
    m = dist(u, v)
    require(a > 0 and s > 0 and events > 0, "empty_exchange")
    na = int(y @ (v - l))
    ns = int(y @ (u - l))
    return ((s - a) / k, m / k, (na - ns) / events, na / a - ns / s, na / events, ns / events)


names = [
    "sub_minus_add_turnover",
    "direct_change_share",
    "combined_minus_wifi_recall",
    "add_minus_sub_exchange",
    "add_recall",
    "sub_recall",
]


def calculate(pop, y, ps):
    n = len(y)
    k = (n + 9) // 10
    small = (n + 19) // 20
    idx = [
        [np.argsort(-ps[s, c, t], kind="stable") for t in ["L", "W", "LW"]] for s, c in settings
    ]
    rng = np.random.default_rng(S["seed"])
    z = np.empty((B + 1, 8, 6))
    details = []
    staged = []
    rows = []
    checks = (
        pd.read_csv(study.OUTPUT / "decisions.csv")
        .query("q==10 and seed==0")
        .set_index(["pop", "spec", "cv"])
    )
    ex = (
        pd.read_csv(study.OUTPUT / "exchange.csv")
        .query("q==10 and seed==0")
        .set_index(["pop", "spec", "cv"])
    )
    paired = pd.read_csv(ref / "paired.csv").set_index(["pop", "contrast", "metric"])
    S["stage"] = "bootstrap_" + pop
    for b in range(B + 1):
        if b % 500 == 0:
            print(pop, b, "/", B, flush=True)
        w = np.bincount(rng.integers(n, size=n), minlength=n) if b else np.ones(n, dtype=int)
        ne = w @ y
        for i, o in enumerate(idx):
            z[b, i] = evaluate(y, w, o, k, ne)
    sd = z[1:].std(axis=0, ddof=1)
    require((sd > 0).all(), "zero_variance")
    crit = float(
        np.quantile(np.abs((z[1:] - z[0]) / sd).max(axis=(1, 2)), 0.975, method="higher")
    )
    S["critical_" + pop] = crit
    for i, (s, c) in enumerate(settings):
        key = dict(pop=pop, spec=s, cv=c)
        f = checks.loc[pop, s, c]
        l, u, v = [np.isin(np.arange(n), o[:k]) for o in idx[i]]
        require(
            (v & ~l).sum() == f.add_changed and (u & ~l).sum() == f.sub_changed,
            "turnover_check",
        )
        require(abs(z[0, i, 3] * 100 - ex.loc[pop, s, c].gap) < 1e-9, "exchange_check")
        S["matched_points"] += 1
        for j, t in [(4, "LW"), (5, "W")]:
            a = paired.loc[pop, s + "_" + c + "_" + t + "-L", "recall10"]
            require(
                np.allclose(
                    [a.point, a.low, a.high],
                    [z[0, i, j], *np.quantile(z[1:2001, i, j], [0.025, 0.975])],
                    atol=1e-10,
                    rtol=0,
                ),
                "paired_reference",
            )
            S["matched_boot"] += 1
        for j, t in enumerate(names):
            value = z[0, i, j]
            p, q = np.quantile(z[1:, i, j], [0.025, 0.975])
            h = sd[i, j] * crit
            rows.append(
                dict(
                    **key,
                    metric=t,
                    estimate=value,
                    low=p,
                    high=q,
                    sim_low=value - h,
                    sim_high=value + h,
                )
            )
        for tag, x, b in [("add", v, l), ("sub", u, l), ("combined_vs_wifi", v, u)]:
            enter = x & ~b
            leave = b & ~x
            require(enter.sum() == leave.sum() and enter.sum() > 0, "counts")
            details.append(
                dict(
                    **key,
                    comparison=tag,
                    k=k,
                    common=int((x & b).sum()),
                    changed=int(enter.sum()),
                    cases_in=int(y[enter].sum()),
                    cases_out=int(y[leave].sum()),
                    rate_in=y[enter].mean(),
                    rate_out=y[leave].mean(),
                )
            )
        first = idx[i][0][:small]
        eligible = np.ones(n, bool)
        eligible[first] = False
        for tag, o in zip(("L", "W", "LW"), idx[i]):
            later = o[eligible[o]][: k - small]
            require(
                len(later) == k - small and not np.intersect1d(later, first).size, "duplicates"
            )
            staged.append(
                dict(
                    **key,
                    second_source=tag,
                    first_seats=small,
                    next_seats=k - small,
                    first_cases=y[first].sum(),
                    next_cases=y[later].sum(),
                    net_vs_continuing_L=y[later].sum() - y[idx[i][0][small:k]].sum(),
                )
            )
    return rows, details, staged


def main():
    tables = {}
    try:
        src = e.source(study.inputs())
        a, c = [e.read(y, src[y]) for y in (2021, 2022)]
        e.prepare(a, c)
        require(e.state["leave_match"] and not e.state.get("conflicts"), "cohort")
        require(
            all(
                e.state[y + "_sha256"] == v
                for y, v in json.loads((root / "hashes.json").read_text()).items()
            ),
            "source_hash",
        )
        old = study.prediction_cache()
        rows = []
        details = []
        staged = []
        for pop, d in [("all", a), ("refit", a[~a.leave])]:
            y, ps = get(d.sort_index(), pop, old)
            aa, bb, cc = calculate(pop, y, ps)
            rows += aa
            details += bb
            staged += cc
        require(
            [
                len(rows),
                len(details),
                len(staged),
                S["matched_lists"],
                S["matched_boot"],
                S["matched_points"],
            ]
            == [96, 48, 48, 288, 32, 16],
            "counts",
        )
        tables = {"intervals.csv": rows, "overlap.csv": details, "second_round.csv": staged}
        S.update(success=True, stage="done")
    except Exception as ex:
        S.update(
            error=type(ex).__name__,
            lines=[
                x.lineno
                for x in traceback.extract_tb(ex.__traceback__)
                if x.filename.endswith(".py")
            ],
        )
        if type(ex) == ValueError and e.re.fullmatch("[a-z_]{1,60}", str(ex)):
            S["reason"] = str(ex)
        traceback.print_exc()
    dest = study.save_results(
        "direct", S, {f: pd.DataFrame(a).to_csv(index=False) for f, a in tables.items()}
    )
    print(dest.name)
    return int(not S["success"])


if __name__ == "__main__":
    sys.exit(main())
