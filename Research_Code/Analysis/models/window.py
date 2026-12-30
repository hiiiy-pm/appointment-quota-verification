"""Compare monthly cutoffs on the same 2021 cohort and folds."""

from __future__ import annotations
import hashlib, json, sys, time, traceback, platform
from pathlib import Path
import context_engine as e
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

import study

CUTOFFS = (9, 10, 11, 12)
SEED = 2026
N_SPLITS = 5
CAPACITY = 0.10


def require(condition, key):
    if not condition:
        raise ValueError(key)


def top(scores, q):
    n = int(np.ceil(len(scores) * q))
    idx = np.argsort(-scores, kind="stable")[:n]
    out = np.zeros(len(scores), dtype=bool)
    out[idx] = True
    return out


def fit_oof(X, y, groups, folds, tag):
    forbidden = {"leave", "PT", "dedicacion", "event", e.pending, "cred_ptes_acta", e.uid}
    require(not (set(X.columns) & forbidden), "feature_leak_" + tag)
    require(X.columns.is_unique, "duplicate_features_" + tag)
    pred = e.predict(X, y, groups, folds=folds)
    require(pred.shape == (len(y),), "prediction_shape_" + tag)
    require(
        np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1,
        "invalid_predictions_" + tag,
    )
    return pred


def main():
    started = time.time()
    status = {
        "analysis": "monthly_cutoff_sensitivity",
        "success": False,
        "warnings": [],
        "cutoffs_months": list(CUTOFFS),
        "seed": SEED,
        "n_splits": N_SPLITS,
        "capacity": CAPACITY,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "prediction_storage": "in_memory_only",
        "student_level_outputs": False,
    }
    try:
        input_dir = study.inputs()
        src = e.source(input_dir)
        ref_hashes = json.loads((e.root / "hashes.json").read_text(encoding="utf-8"))

        score_rows, allocation_rows = [], []
        source_hashes = {}
        feature_signature = None

        # The December cohort and outcome remain fixed at every monthly cutoff.
        a_full, c_full = [e.read(year, src[year], cutoff_month=12) for year in (2021, 2022)]
        e.prepare(a_full, c_full)
        require(e.state.get("leave_match") is True, "leave_cohort_mismatch")
        full_keep = ~a_full.leave.to_numpy(dtype=bool)
        cohort = a_full.loc[full_keep].copy()
        cohort_index = cohort.index.copy()
        cohort_y = cohort.event.to_numpy(dtype=int)
        cohort_pt = cohort.PT.to_numpy(dtype=int)
        cohort_event = cohort_y.copy()
        require(
            (len(cohort), int(cohort_pt.sum()), int(cohort_y.sum())) == (18371, 345, 2306),
            "fixed_cohort_gate",
        )
        outcome_map = a_full.event.copy()
        leave_map = a_full.leave.copy()
        pt_map = a_full.PT.copy()
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        folds = list(cv.split(cohort, cohort_y, cohort.index.to_numpy()))
        fold_signature = [
            hashlib.sha256(np.asarray(test, dtype=np.int64).tobytes()).hexdigest()
            for _, test in folds
        ]
        require(len(folds) == N_SPLITS, "fold_count")
        require(
            np.array_equal(
                np.sort(np.concatenate([te for _, te in folds])), np.arange(len(cohort))
            ),
            "fold_partition_incomplete",
        )
        require(
            all(not set(cohort.index[tr]) & set(cohort.index[te]) for tr, te in folds),
            "student_overlap",
        )

        for cutoff in CUTOFFS:
            print(f"Reading raw course-level exports through month {cutoff:02d}", flush=True)
            e.state["warnings"] = []
            if cutoff == 12:
                a = a_full
            else:
                a, c = [e.read(year, src[year], cutoff_month=cutoff) for year in (2021, 2022)]
                require(a.index.equals(a_full.index), f"roster_changed_month_{cutoff}")
                require(c.index.equals(c_full.index), f"followup_roster_changed_month_{cutoff}")
                require(a.PT.equals(pt_map), f"PT_changed_month_{cutoff}")
                a["event"] = outcome_map
                a["leave"] = leave_map
            require(a.index.equals(a_full.index), f"full_roster_order_changed_month_{cutoff}")
            keep = ~a.leave.to_numpy(dtype=bool)
            d = a.loc[keep].copy()
            y = d.event.to_numpy(dtype=int)
            pt = d.PT.to_numpy(dtype=int)
            require(d.index.equals(cohort_index), f"cohort_order_changed_month_{cutoff}")
            require(
                np.array_equal(y, cohort_y) and np.array_equal(pt, cohort_pt),
                f"outcome_or_group_changed_month_{cutoff}",
            )
            folds_check = list(cv.split(d, y, d.index.to_numpy()))
            sig = [
                hashlib.sha256(np.asarray(test, dtype=np.int64).tobytes()).hexdigest()
                for _, test in folds_check
            ]
            require(sig == fold_signature, f"folds_not_identical_month_{cutoff}")
            folds = folds_check

            logs = [k for k in d.columns if k.startswith("l_")]
            wifi = [k for k in d.columns if k.startswith("w_")]
            require(len(logs) == 48, f"lms_feature_count_month_{cutoff}")
            require(len(wifi) == 5, f"wifi_feature_count_month_{cutoff}")
            reg = list(e.core)
            require(all(k in d.columns for k in reg), "registration_feature_missing")
            current_signature = (tuple(reg), tuple(logs), tuple(wifi))
            if feature_signature is None:
                feature_signature = current_signature
            require(
                current_signature == feature_signature, f"feature_schema_changed_month_{cutoff}"
            )

            base_cols = reg + logs
            plus_cols = base_cols + wifi
            p = fit_oof(d[base_cols], y, d.index.to_numpy(), folds, f"base_{cutoff}")
            w = fit_oof(d[plus_cols], y, d.index.to_numpy(), folds, f"wifi_{cutoff}")

            source_hashes[str(cutoff)] = {
                "2021_inner_csv_sha256": e.state.get("2021_sha256"),
                "2022_inner_csv_sha256": e.state.get("2022_sha256"),
            }

            for label, pred in (("registration_lms", p), ("registration_lms_wifi", w)):
                auc = roc_auc_score(y, pred)
                ap = average_precision_score(y, pred)
                brier = float(np.mean((pred - y) ** 2))
                score_rows.append(
                    {
                        "cutoff_month": cutoff,
                        "inputs": label,
                        "n": len(y),
                        "events": int(y.sum()),
                        "PT_n": int(pt.sum()),
                        "AUC": auc,
                        "AP": ap,
                        "Brier": brier,
                        "folds": N_SPLITS,
                        "seed": SEED,
                    }
                )

            q = CAPACITY
            k = int(np.ceil(len(y) * q))
            b = top(p, q)
            wsel = top(w, q)
            add = wsel & ~b
            drop = b & ~wsel
            require(int(b.sum()) == k and int(wsel.sum()) == k, "capacity_not_fixed")
            allocation_rows.append(
                {
                    "cutoff_month": cutoff,
                    "capacity": q,
                    "places": k,
                    "base_events_selected": int(y[b].sum()),
                    "wifi_events_selected": int(y[wsel].sum()),
                    "base_PT_selected": int(pt[b].sum()),
                    "wifi_PT_selected": int(pt[wsel].sum()),
                    "base_PT_share": float(pt[b].mean()),
                    "wifi_PT_share": float(pt[wsel].mean()),
                    "wifi_added": int(add.sum()),
                    "wifi_removed": int(drop.sum()),
                    "wifi_turnover_pct_of_places": float(100 * add.sum() / k),
                    "net_event_change": int(y[add].sum() - y[drop].sum()),
                    "net_PT_change": int(pt[add].sum() - pt[drop].sum()),
                    "base_recall": float(y[b].sum() / y.sum()),
                    "wifi_recall": float(y[wsel].sum() / y.sum()),
                }
            )

        for year, key in ((2021, "2021"), (2022, "2022")):
            actual = source_hashes["12"][f"{year}_inner_csv_sha256"]
            expected = ref_hashes[key]
            status.setdefault("source_hash_checks", {})[key] = {
                "actual": actual,
                "expected": expected,
                "match": actual == expected,
            }
        require(
            all(v["match"] for v in status["source_hash_checks"].values()),
            "source_hash_mismatch",
        )
        for cutoff in CUTOFFS:
            require(
                source_hashes[str(cutoff)] == source_hashes["12"],
                f"source_content_changed_month_{cutoff}",
            )

        tables = {
            "cutoff_performance.csv": pd.DataFrame(score_rows),
            "cutoff_allocation.csv": pd.DataFrame(allocation_rows),
        }
        status.update(
            {
                "success": True,
                "all_checks_passed": True,
                "cohort_n": int(len(cohort_index)),
                "cohort_PT": int(cohort_pt.sum()),
                "cohort_events": int(cohort_event.sum()),
                "fold_signature_sha256": fold_signature,
                "folds_common_across_cutoffs": True,
                "source_hashes": source_hashes,
                "result_rows": {k: len(v) for k, v in tables.items()},
                "warnings": [],
            }
        )
        out = study.save_results(
            "window",
            status,
            {
                name: frame.to_csv(index=False, float_format="%.12g")
                for name, frame in tables.items()
            },
        )
        print(f"Saved {out.name}", flush=True)
        return 0
    except Exception as exc:
        status.update(
            {
                "success": False,
                "all_checks_passed": False,
                "error_type": type(exc).__name__,
                "warnings": status.get("warnings", []),
            }
        )
        err = study.save_results("window", status, {}) / "status.json"
        traceback.print_exc()
        print(f"Check {err.name}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
