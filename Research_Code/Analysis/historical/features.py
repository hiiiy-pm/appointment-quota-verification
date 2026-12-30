"""December inputs for student-grouped cross-validation."""

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEY = ["caca", "dni_hash", "tit_hash"]
BLOCKS = {
    "pft_events",
    "pft_visits",
    "pft_days_logged",
    "pft_assignment_submissions",
    "pft_test_submissions",
    "pft_total_minutes",
    "resource_events",
    "n_resource_days",
    "n_wifi_days",
}
DAYS = {"pft_days_logged", "n_resource_days", "n_wifi_days"}
REFERENCE = ROOT / "extension" / "ref"
SETTINGS = {"full": "V26", "conservative": "V10"}


def annual(year):
    path = (HERE if year == 2018 else ROOT) / "data" / f"dataset_{year}_hash.zip"
    with zipfile.ZipFile(path) as z:
        (name,) = [
            n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__")
        ]
        content = z.read(name)
    header = content.split(b"\n", 1)[0]
    semi = header.count(b";") > header.count(b",")
    frame = pd.read_csv(
        io.BytesIO(content),
        sep=";" if semi else ",",
        decimal="," if semi else ".",
        low_memory=False,
        encoding="utf-8",
    )
    frame.columns = frame.columns.str.strip().str.lower()
    assert frame.caca.eq(year).all()
    return frame


def build_year(year, registration):
    raw = annual(year)
    months = {}
    for column in raw:
        match = re.fullmatch(r"(.+)_(\d{4})_(\d{1,2})", column)
        if not match:
            continue
        metric = match[1].replace("assigment", "assignment")
        month = int(match[3])
        if metric in BLOCKS and int(match[2]) == year and 9 <= month <= 12:
            months.setdefault(metric, {})[month] = column
            raw[column] = pd.to_numeric(raw[column], errors="coerce").astype("float32")
    group = raw.groupby(KEY, sort=False)
    keep = [c for c in registration if c in raw] + ["dedicacion", "cred_pend_sup_tit"]
    student = group[keep].first()
    student["n_courses"] = group.size()
    dates = pd.to_datetime(raw.baja_fecha, format="%Y-%m-%d", errors="coerce")
    assert dates.notna().sum() == raw.baja_fecha.notna().sum()
    first = dates.groupby([raw[c] for c in KEY], sort=False).min()
    student["baja_fecha"] = first.reindex(student.index).dt.strftime("%Y-%m-%d")
    features = pd.DataFrame(index=student.index)
    for metric, by_month in months.items():
        cols = [by_month[m] for m in sorted(by_month)]
        assert len(cols) == 4
        values = group[cols].max() if metric in DAYS else group[cols].sum(min_count=1)
        zero = values.fillna(0)
        features[metric + "_sum"] = values.sum(axis=1, min_count=1)
        features[metric + "_active_months"] = (zero > 0).sum(axis=1)
        features[metric + "_last"] = values.iloc[:, -1]
        features[metric + "_trend"] = zero.iloc[:, -1] - zero.iloc[:, :-1].mean(axis=1)
        features[metric + "_missing_months"] = values.isna().sum(axis=1)
        if metric == "pft_events":
            features["lms_coverage_mean"] = (
                group[cols].count().div(student.n_courses, axis=0).mean(axis=1)
            )
    return student.reset_index(), features.reset_index()


def csv_precision(frame):
    """Preserve the decimal conversion used between the original feature and fitting stages."""
    stream = io.StringIO()
    frame.to_csv(stream, index=False)
    stream.seek(0)
    return pd.read_csv(
        stream, dtype={"dni_hash": str, "tit_hash": str}, low_memory=False
    )


def build():
    reg = {
        r.baseline: r.variables.split(";")
        for r in pd.read_csv(REFERENCE / "p11_registration_variables.csv").itertuples()
    }
    assert list(reg) == list(SETTINGS) and [len(x) for x in reg.values()] == [26, 10]
    records, activity = zip(*(build_year(y, reg["full"]) for y in (2018, 2021, 2022)))
    base = csv_precision(pd.concat(records, ignore_index=True))
    features = csv_precision(pd.concat(activity, ignore_index=True))
    assert len(base) == len(features) == 60924
    assert base[KEY].equals(features[KEY])
    x = base.loc[base.caca.eq(2021)].merge(
        features, on=KEY, sort=False, validate="one_to_one"
    )
    assert x.dni_hash.nunique() == len(x) == 20264
    x["outcome"] = ~x.dni_hash.isin(
        base.loc[base.caca.eq(2022), "dni_hash"]
    ) & x.cred_pend_sup_tit.gt(0)
    x["exclude"] = x.baja_fecha.fillna("").between("2021-09-01", "2021-12-31")
    wifi = [c for c in features if c.startswith("n_wifi_days")]
    lms = [c for c in features if c not in KEY + wifi]
    assert (len(lms), len(wifi)) == (41, 5)
    x[wifi] = x[wifi].fillna(0)
    return x, reg, lms, wifi
