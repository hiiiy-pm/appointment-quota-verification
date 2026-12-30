"""Coverage, calibration and attribute inference conditional on fitted scores."""

import study
import context_engine as e
from context_engine import (
    np,
    pd,
    require,
    save,
    root,
    state,
    roc_auc_score,
    average_precision_score,
)
from scipy.special import expit, logit
import io, json, sys, traceback, time
from pathlib import Path

B = 1000


def progress(name):
    state["stage"] = name
    print(time.strftime("%H:%M:%S"), name, flush=True)


def interval(v):
    finite = np.asarray(v)[np.isfinite(v)]
    return dict(
        low=np.quantile(finite, 0.025) if len(finite) else np.nan,
        high=np.quantile(finite, 0.975) if len(finite) else np.nan,
        draws=len(finite),
    )


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def cells(d, cols):
    return pd.factorize(pd.MultiIndex.from_frame(d[cols]))[0] if cols else np.zeros(len(d), int)


def mh(d, cols, target):
    g = d.PT.to_numpy(int)
    y = d[target].to_numpy(int)
    u = pd.factorize(d.index)[0]
    cid = cells(d, cols)
    keys = cid * 4 + 2 * g + y
    K = 4 * (1 + cid.max())

    def calc(w):
        t = np.bincount(keys, weights=w, minlength=K).reshape(-1, 4)
        f0, f1, p0, p1 = t.T
        n = t.sum(1).clip(1)
        return ratio((p1 * f0 / n).sum(), (p0 * f1 / n).sum())

    m = int(u.max() + 1)
    rng = np.random.default_rng(2026)
    pt = np.bincount(cid, weights=g)
    ft = np.bincount(cid, weights=1 - g)
    ok = (pt > 0) & (ft > 0)
    require(np.isfinite(calc(None)), "undefined_mh")
    vals = [calc(np.bincount(rng.integers(m, size=m), minlength=m)[u]) for _ in range(B)]
    return dict(
        OR=calc(None),
        n=len(d),
        mixed_strata=ok.sum(),
        mixed_records=ok[cid].sum(),
        mixed_PT=pt[ok].sum(),
        **interval(vals)
    )


def coverage(a, c):
    progress("01 coverage and student-cluster bootstrap")
    d = pd.concat([a, c]).copy()
    d["no_wifi"] = d.w_n_wifi_days_total.eq(0)
    d["no_lms"] = (
        d[[k for k in d if k.startswith("l_") and k.endswith("_total")]]
        .fillna(0)
        .le(0)
        .all(axis=1)
    )
    d["credits"] = d.cred_mat_total.round(1)
    d["year"] = [2021] * len(a) + [2022] * len(c)
    d["activity"] = pd.qcut(
        d.l_pft_days_logged_total / d.courses, 4, labels=False, duplicates="drop"
    )
    rows = []
    s = []
    for yr, x in [("pooled", d), ("2021", d[d.year == 2021]), ("2022", d[d.year == 2022])]:
        for k in ["no_wifi", "no_lms"]:
            for group, v in x.groupby("PT"):
                s.append(
                    dict(
                        year=yr,
                        missing=k,
                        PT=group,
                        n=len(v),
                        count=v[k].sum(),
                        share=v[k].mean(),
                    )
                )
    save("coverage_by_year", s)
    for k in ["no_wifi", "no_lms"]:
        for cols in [
            [],
            ["credits", "courses"],
            ["tit_hash"],
            ["credits", "courses", "tit_hash"],
            ["credits", "courses", "tit_hash", "year"],
        ]:
            rows.append(dict(missing=k, strata="+".join(cols) or "none", **mh(d, cols, k)))
    rows.append(
        dict(
            missing="no_wifi_lms_active",
            strata="load+degree+activity",
            **mh(d[~d.no_lms], ["credits", "courses", "tit_hash", "activity"], "no_wifi")
        )
    )
    save("coverage_adjusted", rows)
    gaps = []
    for _, x in d.groupby("tit_hash"):
        g = x.PT.to_numpy()
        if min(g.sum(), len(g) - g.sum()) >= 10:
            gaps.append(x.no_wifi[g == 1].mean() - x.no_wifi[g == 0].mean())
    if gaps:
        save(
            "degree_summary",
            [
                dict(
                    eligible=len(gaps),
                    positive=sum(t > 0 for t in gaps),
                    median_gap=np.median(gaps),
                    min_gap=min(gaps),
                    max_gap=max(gaps),
                )
            ],
        )
    return d


def outcomes(a, c):
    progress("02 outcome definitions and risk differences")
    absent = ~a.index.isin(c.index)
    p = a[e.pending].to_numpy()
    t = []
    rr = []
    for sample, mask in [
        ("all", np.ones(len(a), bool)),
        ("exclude_leave", ~a.leave.to_numpy()),
    ]:
        for outcome, ok, y in [
            ("main", mask, a.event.to_numpy()),
            ("gt6", mask, absent & (p > 6)),
            ("exclude_possible_completions", mask & ~(absent & (p <= 0)), a.event.to_numpy()),
            ("absent", mask, absent),
            ("post_alert_restriction", mask & (p > a.cred_mat_total.to_numpy()), absent),
        ]:
            if sample == "exclude_leave" and outcome != "main":
                continue
            g = a.PT.to_numpy()[ok]
            m = a.w_n_wifi_days_total.eq(0).to_numpy()[ok]
            y = y[ok].astype(int)
            k = np.bincount(4 * g + 2 * m + y, minlength=8)
            rng = np.random.default_rng(2026)
            z = np.vstack([k, rng.multinomial(len(g), k / k.sum(), size=B)]).reshape(
                -1, 2, 2, 2
            )
            risk = ratio(z[:, :, :, 1], z.sum(3))
            rd = risk[:, :, 1] - risk[:, :, 0]
            rel = ratio(risk[:, :, 1], risk[:, :, 0])
            for j in [0, 1]:
                t.append(
                    dict(
                        sample=sample,
                        outcome=outcome,
                        PT=j,
                        n=(g == j).sum(),
                        events=y[g == j].sum(),
                        n_missing=z[0, j, 1].sum(),
                        events_missing=z[0, j, 1, 1],
                        risk_missing=risk[0, j, 1],
                        risk_recorded=risk[0, j, 0],
                        RD=rd[0, j],
                        RR=rel[0, j],
                    )
                )
            for name, v in [
                ("RD_PT_minus_FT", rd[:, 1] - rd[:, 0]),
                ("RR_PT_over_FT", ratio(rel[:, 1], rel[:, 0])),
                ("RD_PT", rd[:, 1]),
                ("RD_FT", rd[:, 0]),
            ]:
                rr.append(
                    dict(
                        sample=sample,
                        outcome=outcome,
                        metric=name,
                        value=v[0],
                        **interval(v[1:])
                    )
                )
    save("outcome_groups", t)
    save("risk_contrasts", rr)


def foldset(d, y):
    return list(e.StratifiedGroupKFold(5).split(d, y, d.index.to_numpy()))


def score(d, y, cols, folds):
    require(
        not set(cols)
        & {
            "leave",
            "baja_fecha",
            "PT",
            "dedicacion",
            "event",
            e.pending,
            "cred_ptes_acta",
            e.uid,
        },
        "feature_leak",
    )
    require(len(set(cols)) == len(cols), "duplicate_features")
    require(
        np.array_equal(np.sort(np.concatenate([j for i, j in folds])), np.arange(len(d))),
        "oof_partition",
    )
    for i, j in folds:
        require(
            len(j) > 0 and len(i) + len(j) == len(y) and not set(d.index[i]) & set(d.index[j]),
            "fold_overlap",
        )
    return e.predict(d[cols], y, d.index.to_numpy(), folds=folds)


def calibration_coefficients(y, x):
    """Fit the unpenalised logistic recalibration by solving both score equations."""
    coefficients = np.array([0.0, 1.0])
    for _ in range(40):
        fitted = expit(coefficients[0] + coefficients[1] * x)
        residual = fitted - y
        gradient = np.array([residual.mean(), np.mean(residual * x)])
        score = float(np.max(np.abs(gradient)))
        if score <= 1e-14:
            state["calibration_fits"] = state.get("calibration_fits", 0) + 1
            state["max_calibration_score"] = max(state.get("max_calibration_score", 0.0), score)
            return coefficients
        weight = fitted * (1.0 - fitted)
        cross = np.mean(weight * x)
        hessian = np.array([[weight.mean(), cross], [cross, np.mean(weight * x * x)]])
        coefficients -= np.linalg.solve(hessian, gradient)
    raise ArithmeticError("Logistic recalibration did not converge")


def calib(d, y, p, meta):
    out = []
    for label, m in [
        ("all", np.ones(len(d), bool)),
        ("PT", d.PT.to_numpy() == 1),
        ("FT", d.PT.to_numpy() == 0),
    ]:
        v = y[m]
        s = p[m]
        x = logit(s.clip(1e-8, 1 - 1e-8))

        intercept, slope = calibration_coefficients(v, x)
        out.append(
            dict(
                **meta,
                group=label,
                n=len(s),
                events=v.sum(),
                OE=v.sum() / s.sum(),
                brier=np.mean((s - v) ** 2),
                intercept=intercept,
                slope=slope,
                converged=True
            )
        )
    return out


def decisions(d, y, p, w, meta):
    g = d.PT.to_numpy()
    out = []
    q = 0.10
    z = e.top(p, q)
    t = e.top(w, q)
    for label, m in [("all", np.ones(len(d), bool)), ("PT", g == 1), ("FT", g == 0)]:
        add = t & ~z & m
        drop = z & ~t & m
        out.append(
            dict(
                **meta,
                capacity=q,
                group=label,
                n=m.sum(),
                events=y[m].sum(),
                before=z[m].sum(),
                after=t[m].sum(),
                swaps_in=add.sum(),
                swaps_out=drop.sum(),
                net_hits=y[add].sum() - y[drop].sum(),
                net_FP=(1 - y[add]).sum() - (1 - y[drop]).sum(),
                **{
                    prefix + k: v
                    for prefix, a in [("pre_", z), ("post_", t)]
                    for k, v in e.rates(y, g, a).items()
                    if label == "all"
                }
            )
        )
    return out


def calibration_and_allocation(a, logs, wifi):
    """Estimate T10/S calibration and allocation rates for Table C.3 and Figure C.4."""
    calibration, allocation = [], []
    for mode, d in [("all", a), ("refit", a[~a.leave])]:
        progress("T10/S " + mode)
        y = d.event.to_numpy()
        folds = foldset(d, y)
        fields = e.core + logs
        base = score(d, y, fields, folds)
        added = score(d, y, fields + wifi, folds)
        meta = dict(block="both", mode=mode, model="HGB")
        allocation.extend(decisions(d, y, base, added, meta))
        for label, pred in [("base", base), ("plus_wifi", added)]:
            calibration.extend(calib(d, y, pred, dict(**meta, inputs=label)))
    save("calibration", calibration)
    save("list_changes", allocation)


def privacy(d, logs, wifi):
    progress("Study-mode inference")
    y = d.PT.to_numpy()
    fl = foldset(d, y)
    x = d.copy()
    for k in logs:
        if k.endswith(("_total", "_last", "_trend")):
            x[k] = x[k] / d.courses
    inputs = {
        "wifi": wifi,
        "lms": logs,
        "lms_wifi": logs + wifi,
        "reg10": e.core,
        "reg10_lms": e.core + logs,
        "reg10_all": e.core + logs + wifi,
        "reg26": e.core + e.load,
        "reg26_lms": e.core + e.load + logs,
        "reg26_all": e.core + e.load + logs + wifi,
    }
    predictions = {}
    pooled = []
    out = []
    pairs = []
    for tag, cols in inputs.items():
        progress("Study mode " + tag)
        p = score(x, y, cols, fl)
        predictions[tag] = p
        f, t, _ = e.roc_curve(y, p, drop_intermediate=False)
        cap = 0.01
        j = np.where(f <= cap)[0][-1]
        pooled.append(
            dict(
                inputs=tag,
                auc=roc_auc_score(y, p),
                AP=average_precision_score(y, p),
                prevalence=y.mean(),
                cap=cap,
                FPR=f[j],
                TPR=t[j],
            )
        )
    save("privacy_pooled", pooled)
    groups = (
        pd.Series(np.arange(len(d)))
        .groupby(cells(d, ["credits", "courses"]))
        .indices
    )
    ix = [i for i in groups.values() if len(i) > 1 and 0 < y[i].sum() < len(i)]
    require(len(ix) > 0, "no_mixed_cells")
    n = np.array([len(i) for i in ix])
    g = np.array([y[i].sum() for i in ix])
    Z = np.array([[roc_auc_score(y[i], p[i]) for p in predictions.values()] for i in ix])
    weights = g * (n - g)
    rng = np.random.default_rng(2026)
    sims = np.empty((B, len(predictions)))
    for j in range(B):
        h = rng.integers(len(ix), size=len(ix))
        sims[j] = np.average(Z[h], axis=0, weights=weights[h])
    mu = np.average(Z, axis=0, weights=weights)
    st = "load"
    for j, tag in enumerate(predictions):
        out.append(
            dict(
                strata=st,
                inputs=tag,
                mixed=len(ix),
                n=n.sum(),
                PT=g.sum(),
                largest_weight=weights.max() / weights.sum(),
                pair_auc=mu[j],
                equal_auc=Z[:, j].mean(),
                pt_auc=np.average(Z[:, j], weights=g),
                **interval(sims[:, j])
            )
        )
    for name in ["lms", "reg10_lms", "reg26_lms"]:
        alt = "lms_wifi" if name == "lms" else name.replace("_lms", "_all")
        i, j = list(predictions).index(name), list(predictions).index(alt)
        pairs.append(
            dict(
                strata=st,
                base=name,
                added="wifi",
                delta=mu[j] - mu[i],
                **interval(sims[:, j] - sims[:, i])
            )
        )
    save("privacy_matched", out)
    save("privacy_increments", pairs)


def main():
    start = time.time()
    state.update(bootstrap=B, scipy=__import__("scipy").__version__)
    try:
        src = e.source(study.inputs())
        a, c = [e.read(y, src[y]) for y in [2021, 2022]]
        e.prepare(a, c)
        require(
            state["leave_match"]
            and not state.get("conflicts")
            and not state["2021_missing"]
            and not state["2022_missing"],
            "input_mismatch",
        )
        require(
            a.dedicacion[a.PT == 1].iloc[0] == c.dedicacion[c.PT == 1].iloc[0],
            "PT_code_changed",
        )
        h = json.loads((root / "hashes.json").read_text())
        state["same_data"] = all(state[y + "_sha256"] == h[y] for y in h)
        if not state["same_data"]:
            state["warnings"].append("raw_hash_diff")
        d = coverage(a, c)
        outcomes(a, c)
        logs = [k for k in a if k.startswith("l_")]
        wifi = [k for k in a if k.startswith("w_")]
        require(len(logs) == 48 and len(wifi) == 5, "log_schema")
        save(
            "predictor_manifest",
            [
                dict(block=name, position=i + 1, feature=k)
                for name, cols in [
                    ("reg10", e.core),
                    ("load16", e.load),
                    ("LMS", logs),
                    ("wifi", wifi),
                ]
                for i, k in enumerate(cols)
            ],
        )
        calibration_and_allocation(a, logs, wifi)
        privacy(d, logs, wifi)
        progress("Validate study counts and calibration")
        require(state.get("calibration_fits") == 12, "calibration_count")

        z = pd.read_csv(io.StringIO(e.tables["list_changes"]))
        require((z.net_hits + z.net_FP == z.after - z.before).all(), "net_list_identity")
        require(z[z.group == "all"].eval("after == before").all(), "capacity_mismatch")
        if not pd.read_csv(io.StringIO(e.tables["calibration"])).converged.all():
            state["warnings"].append("calibration_fit")
        for k in [
            "coverage_adjusted",
            "risk_contrasts",
            "privacy_matched",
            "privacy_increments",
        ]:
            if pd.read_csv(io.StringIO(e.tables[k])).draws.min() < B:
                state["warnings"].append(k + "_undefined_draws")
        for name, count in [
            ("list_changes", 6),
            ("calibration", 12),
            ("coverage_by_year", 12),
            ("coverage_adjusted", 11),
            ("outcome_groups", 12),
            ("risk_contrasts", 24),
            ("privacy_matched", 9),
            ("privacy_pooled", 9),
            ("privacy_increments", 3),
        ]:
            require(len(e.tables[name].splitlines()) == count + 1, "shape_" + name)
        state.update(success=True, stage="done")
    except Exception as ex:
        traceback.print_exc()
        state.update(
            error_type=type(ex).__name__,
            lines=[
                v.lineno
                for v in traceback.extract_tb(ex.__traceback__)
                if Path(v.filename).name in ("context_engine.py", "context.py")
            ],
        )
        if isinstance(ex, ValueError) and e.re.fullmatch("[a-z_0-9]{1,60}", str(ex)):
            state["reason"] = str(ex)
    state["elapsed_s"] = round(time.time() - start)
    state["fit_checks_passed"] = bool(
        state["success"] and state.get("checks_passed") and not state["warnings"]
    )
    for k in list(state):
        if k.endswith("_schema"):
            del state[k]
    for contents in e.tables.values():
        require(
            not set(contents.splitlines()[0].split(","))
            & {"dni_hash", "tit_hash", "USER_ID", "student_id", "uid"},
            "id_column",
        )
    path = study.save_results("context", state, {k + ".csv": v for k, v in e.tables.items()})
    print(path.name, flush=True)
    return int(not state["fit_checks_passed"])


if __name__ == "__main__":
    sys.exit(main())
