"""Simultaneous intervals for cumulative and adjacent capacity bands."""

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
)
ref = study.RESULTS / "main"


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
        for tag in ["L", "W"]:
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
            for folder in (old, study.CACHE / "simultaneous"):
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
                folder = study.CACHE / "simultaneous"
                folder.mkdir(exist_ok=True, parents=True)
                np.save(folder / (name + ".npy"), p, allow_pickle=False)
                S["fitted"] += 1
            data[spec, cv, tag] = p
            S["matched_lists"] += 6
    return y, data


def hits(ix, y, w, k):
    # Traverse the ranked list once, including partial multiplicities at every cutoff.
    count = w[ix]
    cum = np.cumsum(count)
    pos = y[ix]
    j = np.searchsorted(cum, k)
    return np.cumsum(count * pos)[j] - (cum[j] - k) * pos[j]


def compute(y, scores, nboot, verbose=True):
    rng = np.random.default_rng(6172026)
    n = len(y)
    k = (n * qs + 99) // 100
    ix = {key: np.argsort(-p, kind="stable") for key, p in scores.items()}
    out = np.empty((nboot + 1, len(settings), len(k)))
    for b in range(nboot + 1):
        if verbose and b % 500 == 0:
            print("Resamples", b, "/", nboot, flush=True)
        w = np.bincount(rng.integers(n, size=n), minlength=n) if b else np.ones(n, dtype=int)
        events = w @ y
        require(events > 0, "no_event_draw")
        for i, (s, c) in enumerate(settings):
            out[b, i] = (hits(ix[s, c, "W"], y, w, k) - hits(ix[s, c, "L"], y, w, k)) / events
    return out


def profile(x):
    # Across 48 cumulative differences and 40 adjacent-band differences within population.
    # Bonferroni over the two populations does not require their independence.
    z = np.concatenate((x, np.diff(x, axis=2)), axis=2)
    sd = z[1:].std(axis=0, ddof=1)
    require((sd > 0).all(), "zero_variance")
    mx = np.abs((z[1:] - z[0]) / sd).max(axis=(1, 2))
    crit = np.quantile(mx, 0.975, method="higher")
    return z, crit, z[0] - crit * sd, z[0] + crit * sd


def calculate(pop, y, scores):
    S["stage"] = "bootstrap_" + pop
    x = compute(y, scores, B)
    chk = pd.read_csv(ref / "paired.csv").set_index(["pop", "contrast", "metric"])
    z, crit, lo, hi = profile(x)
    S["critical_" + pop] = float(crit)
    rows = []
    adj = []
    for i, (s, c) in enumerate(settings):
        v = chk.loc[pop, s + "_" + c + "_W-L", "recall10"]
        require(
            np.allclose(
                [v.point, v.low, v.high],
                [x[0, i, 1], *np.quantile(x[1:2001, i, 1], [0.025, 0.975])],
                atol=1e-10,
                rtol=0,
            ),
            "bootstrap_reference",
        )
        S["matched_boot"] += 1
        for j in range(11):
            q = int(qs[j] if j < 6 else qs[j - 5])
            a = z[:, i, j]
            u, v = np.quantile(a[1:], [0.025, 0.975])
            rows.append(
                dict(
                    pop=pop,
                    spec=s,
                    cv=c,
                    lower_capacity=0 if j < 6 else q - 5,
                    capacity=q,
                    kind="cumulative" if j < 6 else "band",
                    net_cases=round(a[0] * y.sum()),
                    recall_delta=a[0],
                    pointwise_low=u,
                    pointwise_high=v,
                    sim_low=lo[i, j],
                    sim_high=hi[i, j],
                )
            )
        for j in range(5):
            a, b = x[:, i, j], x[:, i, j + 1]
            adj.append(
                dict(
                    pop=pop,
                    spec=s,
                    cv=c,
                    q1=int(qs[j]),
                    q2=int(qs[j + 1]),
                    direction=int(a[0] < 0 < b[0]) - int(a[0] > 0 > b[0]),
                    strict_L_to_W=bool(hi[i, j] < 0 < lo[i, j + 1]),
                    strict_W_to_L=bool(lo[i, j] > 0 > hi[i, j + 1]),
                    draw_share_L_to_W=np.mean((a[1:] < 0) & (b[1:] > 0)),
                    draw_share_W_to_L=np.mean((a[1:] > 0) & (b[1:] < 0)),
                )
            )
    return rows, adj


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
        adj = []
        for pop, d in [("all", a), ("refit", a[~a.leave])]:
            y, scores = get(d.sort_index(), pop, old)
            u, v = calculate(pop, y, scores)
            rows += u
            adj += v
        require(
            len(rows) == 176
            and len(adj) == 80
            and S["matched_boot"] == 16
            and S["matched_lists"] == 192,
            "counts",
        )
        tables = {"bands.csv": rows, "adjacent.csv": adj}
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
        "simultaneous", S, {f: pd.DataFrame(a).to_csv(index=False) for f, a in tables.items()}
    )
    print(dest.name)
    return int(not S["success"])


if __name__ == "__main__":
    sys.exit(main())
