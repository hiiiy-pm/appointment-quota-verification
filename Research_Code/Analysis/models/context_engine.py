from pathlib import Path
import os, sys, zipfile, re, io, json, hashlib, traceback, platform

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
from linear import trend
import numpy as np, pandas as pd, sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

root = Path(__file__).resolve().parent
state = dict(
    python=platform.python_version(),
    sklearn=sklearn.__version__,
    pandas=pd.__version__,
    numpy=np.__version__,
    success=False,
    checks={},
    stage="input",
    warnings=[],
)
tables = {}


def check(k, a, b):
    state["checks"][k] = dict(actual=int(a), expected=int(b), ok=bool(a == b))


def save(k, v):
    tables[k] = pd.DataFrame(v).to_csv(index=False)


def require(cond, key):
    if not cond:
        raise ValueError(key)


def source(p):
    require(p.exists(), "path_not_found")
    files = (
        [p]
        if p.is_file()
        else [
            f
            for f in p.rglob("*")
            if f.suffix.lower() in (".csv", ".zip")
            and len(f.relative_to(p).parts) <= 6
            and ".venv" not in f.parts
        ]
    )
    found = {}

    def add(name, f, member):
        m = re.search(
            r"(?i)^dataset[_ -]?(202[12])(?:[_ -]hash)?(?:\s*\(\d+\))?\.csv$", Path(name).name
        )
        if (
            not m
            and member
            and re.fullmatch(r"(?i)dataset_(202[12])_hash.zip", f.name)
            and name.lower().endswith(".csv")
            and "__MACOSX" not in name
        ):
            m = re.search(r"(202[12])", f.name)
        if m:
            found.setdefault(int(m[1]), []).append((f, member))

    for f in files:
        if f.suffix.lower() == ".csv":
            add(f.name, f, None)
    if len(found) < 2:
        for f in files:
            if f.suffix.lower() == ".zip" and zipfile.is_zipfile(f):
                with zipfile.ZipFile(f) as z:
                    for name in z.namelist():
                        if "__MACOSX" not in name and not Path(name).name.startswith("."):
                            add(name, f, name)
    require(len(found) == 2, "need_dataset_2021_and_2022")
    for y, items in found.items():
        direct = [t for t in items if t[1] is None]
        require(len(direct or items) == 1, "multiple_data_copies_select_specific_folder")
        found[y] = (direct or items)[0]
    return found


def clean(s):
    return re.sub("[^a-z0-9]+", "_", str(s).lower()).strip("_")


def numeric(x):
    v = pd.to_numeric(x.astype("string").str.replace(",", ".", regex=False), errors="coerce")
    require(not (v.isna() & x.notna()).any(), "numeric_parse")
    return v.astype(float)


core = "tit_hash campus_hash anyo_ingreso nota10_hash nota14_hash preferencia_seleccion anyo_inicio_estudios rend_total_ultimo rend_total_penultimo rend_total_antepenultimo".split()
load = (
    "curso_mas_bajo curso_mas_alto cred_mat_normal cred_mat_movilidad cred_mat_practicas cred_mat_sem_a cred_mat_sem_b cred_mat_anu cred_mat_total".split()
    + ["cred_mat" + str(j) for j in range(1, 7)]
    + ["courses"]
)
logs = "pft_events pft_visits pft_days_logged pft_assigment_submissions pft_test_submissions pft_total_minutes resource_events n_resource_days n_wifi_days".split()
uid = "dni_hash"
pending = "cred_pend_sup_tit"


def _linear_weights(n):
    x = np.arange(n, dtype=float) - (n - 1) / 2
    den = float(x @ x)
    return x / den if den else np.zeros(n)


def read(y, src, cutoff_month=12):
    state["stage"] = "read_" + str(y)
    f, m = src
    if m:
        with zipfile.ZipFile(f) as z:
            raw = z.read(m)
    else:
        raw = f.read_bytes()
    state[str(y) + "_sha256"] = hashlib.sha256(raw).hexdigest()
    head = raw.splitlines()[0].decode("utf-8-sig")
    sep = max([",", ";", "\t", "|"], key=head.count)
    names = [clean(c) for c in head.split(sep)]
    require(uid in names and "asi_hash" in names, "unexpected_header")
    state[str(y) + "_schema"] = [n for n in names if re.fullmatch("[a-z][a-z_0-9]{0,75}", n)]
    aliases = {
        "pft_assignment_submissions": "pft_assigment_submissions",
        "ano_ingreso": "anyo_ingreso",
        "ano_inicio_estudios": "anyo_inicio_estudios",
    }

    def norm(n):
        n = clean(n)
        for a, b in aliases.items():
            n = n.replace(a, b)
        n = re.sub(r"_(09|9)$", "_9", n)
        n = re.sub(r"cred_mat_(\d)$", r"cred_mat\1", n)
        return n

    wanted = set(
        core
        + load
        + [uid, "asi_hash", "dedicacion", pending, "cred_ptes_acta", "caca"]
        + [f"{s}_{y}_{j}" for s in logs for j in range(9, cutoff_month + 1)]
    )
    d = pd.read_csv(
        io.BytesIO(raw),
        sep=sep,
        encoding="utf-8-sig",
        dtype=str,
        usecols=lambda c: norm(c) in wanted or "baja" in norm(c),
        na_values=["NULL", "null", "\\N", "?", "-"],
        keep_default_na=True,
    )
    del raw
    d.columns = [norm(c) for c in d]
    require(d.columns.is_unique, "duplicate_headers")
    missing = sorted(wanted - set(d) - {"courses", "caca", "cred_ptes_acta"})
    state[str(y) + "_missing"] = missing
    require(not set(missing) - set(core + load), "required_columns")
    for k in d:
        if k in (uid, "asi_hash", "dedicacion", "tit_hash", "campus_hash") or "baja" in k:
            d[k] = d[k].astype("string").str.strip().replace("", pd.NA).astype(object)
        else:
            d[k] = numeric(d[k])
    require(
        d[uid].notna().all()
        and d.asi_hash.notna().all()
        and not d.duplicated([uid, "asi_hash"]).any(),
        "invalid_course_keys",
    )
    if "caca" in d:
        require(d.caca.eq(y).all(), "year_mismatch")
    g = d.groupby(uid, sort=True)
    a = g.size().to_frame("courses")
    for k in core + load[:-1] + ["dedicacion", pending, "cred_ptes_acta"]:
        if k not in d:
            continue
        conflicts = int(g[k].nunique().gt(1).sum())
        if conflicts:
            state.setdefault("conflicts", {})[str(y) + k] = conflicts
            require(
                k not in ["tit_hash", "dedicacion", pending, "cred_mat_total"],
                "inconsistent_student_values",
            )
        a[k] = (
            g[k].first()
            if not conflicts
            else g[k].agg(lambda v: v.mode().iloc[0] if v.notna().any() else np.nan)
        )
    target = 566 if y == 2021 else 595
    freq = a.dedicacion.value_counts()
    state[str(y) + "_mode_counts"] = sorted(map(int, freq))
    require(
        len(freq) == 2 and freq.min() == target and a.dedicacion.notna().all(),
        "study_mode_coding",
    )
    a["PT"] = (a.dedicacion == freq.idxmin()).astype(int)
    check(str(y) + "_rows", len(d), 153120 if y == 2021 else 159173)
    check(str(y) + "_n", len(a), 20264 if y == 2021 else 20427)
    require(a.cred_mat_total.notna().all(), "missing_credits")
    for s in logs:
        cols = [f"{s}_{y}_{j}" for j in range(9, cutoff_month + 1)]
        monthly = g[cols].max() if "days" in s else g[cols].sum(min_count=1)
        if s == "n_wifi_days":
            state[str(y) + "_wifi_zeros"] = int(monthly.eq(0).sum().sum())
            require(
                not monthly.lt(0).any().any() and (g[cols].nunique() <= 1).all().all(),
                "wifi_values",
            )
        v = monthly.fillna(0).to_numpy()
        prefix = ("w_" if s == "n_wifi_days" else "l_") + s
        a[prefix + "_total"] = v.sum(1)
        a[prefix + "_last"] = v[:, -1]
        a[prefix + "_trend"] = trend(v, _linear_weights(len(cols)))
        a[prefix + "_months"] = monthly.notna().sum(axis=1)
        a[prefix + "_missing"] = monthly.isna().sum(axis=1)
        if s != "n_wifi_days":
            a[prefix + "_coverage"] = g[cols].count().mean(axis=1) / a.courses
    if y == 2021:
        candidates = [k for k in d if "baja" in k and ("fec" in k or "date" in k)]
        for k in candidates:
            for fmt in ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%Y%m%d", "%d/%m/%y"]:
                t = pd.to_datetime(d[k].str.split().str[0], format=fmt, errors="coerce")
                if t.notna().sum() == d[k].notna().sum() and t.notna().any():
                    a["leave"] = t.groupby(d[uid]).min().between("2021-09-01", "2021-12-31")
                    state["leave_field"] = k
                    state["date_format"] = fmt
                    break
            if "leave" in a:
                break
    return a


def predict(X, y, groups, folds):
    pred = np.full(len(y), np.nan)
    cats = [c for c in X if c in ("tit_hash", "campus_hash")]
    for i, j in folds:
        require(not set(groups[i]) & set(groups[j]), "student_overlap")
        tr, te = X.iloc[i].copy(), X.iloc[j].copy()
        for k in cats:
            tr[k] = tr[k].astype("category")
            te[k] = pd.Categorical(te[k], categories=tr[k].cat.categories)
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            early_stopping=False,
            categorical_features="from_dtype",
            random_state=2026,
        )
        pred[j] = model.fit(tr, y[i]).predict_proba(te)[:, 1]
    require(np.isfinite(pred).all(), "missing_predictions")
    return pred


def rates(y, g, z):
    out = {}
    for l, m in [("PT", g == 1), ("FT", g == 0)]:
        for k, t in [("FPR", 0), ("TPR", 1)]:
            sel = m & (y == t)
            out[l + k] = z[sel].mean() if sel.any() else np.nan
    for k in ("FPR", "TPR"):
        out[k + "gap"] = out["PT" + k] - out["FT" + k]
    return out


def top(p, q):
    z = np.zeros(len(p), bool)
    z[np.argsort(-p, kind="stable")[: int(np.ceil(len(p) * q))]] = True
    return z


def prepare(a, c):
    state["stage"] = "outcome_checks"
    check("overlap", len(a.index.intersection(c.index)), 13624)
    absent = ~a.index.isin(c.index)
    check("absent", absent.sum(), 6640)
    require(not a.loc[absent, pending].isna().any(), "unknown_pending_credits")
    a["event"] = (absent & a[pending].gt(0)).astype(int)
    check("events", a.event.sum(), 3003)
    check("PT_events", a.loc[a.PT == 1, "event"].sum(), 166)
    check("events_gt6", (absent & a[pending].gt(6)).sum(), 2918)
    fields = []
    for k in [pending, "cred_ptes_acta"]:
        if k in a:
            known = absent & a[k].notna()
            fields.append(
                dict(
                    field=k,
                    unknown_absent=(absent & a[k].isna()).sum(),
                    events=(known & a[k].gt(0)).sum(),
                    disagree_known=(known & (a[k].gt(0) != a.event.astype(bool))).sum(),
                )
            )
    save("outcomes", fields)
    if "leave" in a:
        d = a[~a.leave]
        state["leave_counts"] = [len(d), int(d.PT.sum()), int(d.event.sum())]
        state["leave_match"] = state["leave_counts"] == [18371, 345, 2306]
    if not state.get("leave_match"):
        state["warnings"].append("pre_alert_leave_not_matched_skipped")
    both = pd.concat([a, c])
    for g, d in both.groupby("PT"):
        miss = d.w_n_wifi_days_total.eq(0)
        check("coverage_per_1000_" + str(g), round(1000 * miss.mean()), 460 if g else 233)
    state["checks_passed"] = all(v["ok"] for v in state["checks"].values())
    require(state["checks_passed"], "manuscript_counts_mismatch")
    if set(core + load) - set(a):
        state["warnings"].append("incomplete_registration_sets")
