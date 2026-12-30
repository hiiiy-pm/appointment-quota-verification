"""Reproduce the numbered figures and tables."""

import argparse
import csv
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
from models.study import ROOT, RESULTS, OUTPUT, validate, verify_files
from aggregate.tables import TABLES, export
from aggregate.inputs import MODELS, MODEL_CHECKS

STEPS = (
    "rankings",
    "context",
    "rank_bands",
    "capacity",
    "simultaneous",
    "decisions",
    "exchange",
    "direct",
    "exclusive",
    "bounds",
    "transfer",
    "sensitivity",
    "disagreement",
    "continuity_bounds",
    "continuity",
    "entrants",
    "staged",
    "turnover",
    "policies",
    "review_tasks",
    "extensions",
    "returned",
    "historical",
    "outcome_review",
    "replay",
    "limits",
    "protection",
    "validated",
    "offerbands",
    "restorations",
    "comparators",
    "graphical_toc",
    "booking_levels",
)
FIGURES = ("1", "2", "3", "T1", "D1", "D2", "G1", "G2")


def model_inputs(name, strict=False):
    """Require complete fitted inputs for the specified analysis."""
    folder = OUTPUT / "models" / name
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if not status["success"] or not status.get("same_data", True):
        raise ValueError(f"Inspect output/models/{name}/status.json")
    if status.get("warnings") or not all(v["ok"] for v in status.get("checks", {}).values()):
        raise ValueError(f"Data or model check failed for {name}.")
    if name == "context" and not (
        status["fit_checks_passed"] and status["checks_passed"]
        and len(status["checks"]) == 11 and status["bootstrap"] == 1000
        and status["calibration_fits"] == 12 and status["max_calibration_score"] <= 1e-14
    ):
        raise ValueError("Calibration or data checks failed.")
    targets = {
        "rankings": {"draws": 2000, "repeats": 10},
        "monthly": {"draws": 200},
        "turnover": {"current_matches": 168, "draws": 2000},
        "continuity": {"current_matches": 48},
        "sensitivity": {"current_matches": 12},
        "direct": {"draws": 5000, "matched_lists": 288, "matched_points": 16, "matched_boot": 32},
        "simultaneous": {"draws": 5000, "matched_lists": 192, "matched_boot": 16},
        "window": {"all_checks_passed": True},
        "transfer": {"steps": {"programme": "done", "annual_A": "done"}},
    }
    for field, expected in targets.get(name, {}).items():
        if status.get(field) != expected:
            raise ValueError(f"Unexpected {field} in {name}.")
    refs = sorted((RESULTS / MODELS[name]).glob("*.csv"))
    if not refs:
        raise ValueError(f"Missing comparison data for {name}")
    for ref in refs:
        fitted = folder / ref.name
        if strict:
            with ref.open(encoding="utf-8-sig", newline="") as src, fitted.open(encoding="utf-8-sig", newline="") as dst:
                if list(csv.reader(src)) != list(csv.reader(dst)):
                    raise ValueError(f"Different estimates in {name}/{ref.name}")
        else:
            import pandas as pd
            pd.testing.assert_frame_equal(pd.read_csv(ref), pd.read_csv(fitted),
                                          check_dtype=False, rtol=1e-10, atol=1e-10)


def run_script(folder, name, *options):
    print(f"Running {folder}/{name}.py", flush=True)
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / folder / (name + ".py")), *options],
        env=dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg"),
        cwd=ROOT,
        capture_output=folder == "aggregate",
        encoding="utf-8",
    )
    if result.returncode:
        if result.stdout or result.stderr:
            sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"Check failed in {folder}/{name}.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    raw = parser.add_mutually_exclusive_group()
    raw.add_argument(
        "--refit",
        action="store_true",
        help="Fit the requested models from the annual files before reproducing the displays.",
    )
    raw.add_argument(
        "--check-refit",
        action="store_true",
        help="Check model outputs already generated under output/models/.",
    )
    display = parser.add_mutually_exclusive_group()
    display.add_argument(
        "--entrants",
        action="store_true",
        help="Reproduce only the entrant decomposition (Figure C.1). Use --refit to fit just the equal-replacement analysis.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require identical CSV field text, including the full precision of numeric fields.",
    )
    args = parser.parse_args()
    (OUTPUT / "tables").mkdir(parents=True, exist_ok=True)
    if args.strict and not (args.refit or args.check_refit):
        parser.error("--strict requires --refit or --check-refit")
    print(f"Verified {validate()} reference files.", flush=True)
    fitted = args.refit or args.check_refit
    if fitted:
        for name in (("turnover",) if args.entrants else MODELS):
            if args.refit:
                for step in MODEL_CHECKS.get(name, ()):
                    run_script("aggregate", step, "--fitted")
                run_script("models", name)
            model_inputs(name, args.strict)
        if args.refit and not args.entrants:
            run_script("historical", "fit")
    if args.entrants:
        options = ["--turnover-only"] if fitted else []
        run_script("aggregate", "turnover", *options)
        tables = []
    else:
        mode = "--fitted" if fitted else "--derived"
        for step in STEPS:
            run_script("aggregate", step, mode)
        tables = sorted(RESULTS.glob("*.csv"))
    for ref in tables:
        if (OUTPUT / ref.name).read_text(encoding="utf-8").splitlines() != ref.read_text(
            encoding="utf-8"
        ).splitlines():
            raise ValueError(f"Mismatch in {ref.name}")
    if args.entrants:
        names = ["decomposition.csv"]
        expected = "7ca53a0122adec47e315fb38b517ebc63d29a62a9b25ed10e57344000a422693"
    else:
        names = [
            "continuity_bounds.csv",
            "decisions.csv",
            "decomposition.csv",
            "exchange.csv",
            "exclusive.csv",
            "rank_bands.csv",
            "staged.csv",
        ]
        expected = "8c0598ac90d29f31ce2030a9618f48f3d1f9bd3d6badd236497ad74dc9421581"
    verified = verify_files(OUTPUT, names, expected, normalize=True)
    if args.entrants:
        for path in [
            OUTPUT / "Figure_2.csv",
            *(
                OUTPUT / "figures" / ("Figure_2." + suffix)
                for suffix in ("pdf", "svg", "tif", "png")
            ),
        ]:
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing output {path.name}")
        print("Verified the decomposition and generated the entrant plot for all 16 settings.")
        return
    export()
    subprocess.run([sys.executable,"-B",str(ROOT/"stress"/"verify.py")],check=True,cwd=ROOT)
    subprocess.run([sys.executable,"-B",str(ROOT/"aggregate"/"publication.py")],check=True,cwd=ROOT)
    subprocess.run([sys.executable,"-B",str(ROOT/"framework.py")],check=True,cwd=ROOT)
    subprocess.run([sys.executable,"-B",str(ROOT/"temporal"/"check.py")],check=True,cwd=ROOT)
    subprocess.run([sys.executable,"-B",str(ROOT/"temporal"/"continuity.py")],check=True,cwd=ROOT)
    for script in ("continuation.py", "common.py", "extremes.py", "rank_check.py", "policy_meaning.py"):
        subprocess.run([sys.executable, "-B", str(ROOT/"secondary"/script)],check=True,cwd=ROOT)
    files = [OUTPUT / "tables" / f"Table_{n}.csv" for n in TABLES]
    files.extend(OUTPUT / "tables" / f"Table_{n}.csv" for n in ("4","W1","W2","W3","X1"))
    files.extend(
        OUTPUT / "figures" / f"Figure_{n}.{ext}" for n in FIGURES for ext in ("pdf", "svg")
    )
    files.extend(
        OUTPUT / "figures" / f"Figure_{n}.{ext}"
        for n in ("1", "2", "3")
        for ext in ("tif", "png")
    )
    files.extend(
        [
            OUTPUT / "Figure_2.csv",
            OUTPUT / "Figure_1.csv",
            OUTPUT / "Figure_3.csv",
            OUTPUT / "Figure_T1.csv",
            OUTPUT / "entrant_sensitivity.csv",
        ]
    )
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing output {path.name}")
    print(
        f"Matched {len(tables) + verified} aggregate CSVs. Generated {len(FIGURES)} numbered figures."
    )


if __name__ == "__main__":
    main()
