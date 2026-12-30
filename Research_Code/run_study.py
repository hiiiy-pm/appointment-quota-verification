"""Reproduce the article figures, tables and supporting information."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

sys.dont_write_bytecode = True
from fit_study import fit

BASE = Path(__file__).resolve().parent
DISTRIBUTION = BASE.parent if (BASE.parent / 'Submission_Files').is_dir() else BASE
ZENODO = 'https://zenodo.org/api/records/17239943/files/'
UCI = 'https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip'
DATA = {
    'dataset_2018_hash.zip': (ZENODO + 'dataset_2018_hash.zip/content',
                              '06d7edb296560e91080aa3d67276b1b6f6f6ab8ecd3b05fcfedcb36d74d946a4'),
    'dataset_2021_hash.zip': (ZENODO + 'dataset_2021_hash.zip/content',
                              '6722c90066bf0eba2a67c83dcbb03e75fc86dffd217363948eab3c97fc3594cc'),
    'dataset_2022_hash.zip': (ZENODO + 'dataset_2022_hash.zip/content',
                              '5da43877b53a0efea334360b8d1abc86d04675cb9df706d44c6d53e260cea91f'),
    'OULAD.zip': (UCI, 'f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4'),
}

ANNUAL_CSV = {
    "2021": "3b116db8d5ac0462aa33dd278237e7878122687df659f27b5a17d555dd539a29",
    "2022": "a3a091f687d493bc31b3c34bb1e52798b096f3b2a2441c5d91bc549d766af364"
}


SERIES = {'batch_timings': {'R2': 'performance/followup/batch_timings.csv',
                   'Linux': 'batch_timings.csv',
                   'R3': 'performance/repeat/batch_timings.csv',
                   'R1': 'performance/replication/batch_timings.csv',
                   'W1': 'performance/windows_1/batch_timings.csv',
                   'W2': 'performance/windows_2/batch_timings.csv',
                   'W3': 'performance/windows_3/batch_timings.csv',
                   'W4': 'performance/windows_4/batch_timings.csv'},
 'first_event': {'W2': 'performance/windows_2/first_event.csv',
                 'W3': 'performance/windows_3/first_event.csv'},
 'interleaved_blocks': {'C31': 'performance/interleaved/paired31.csv',
                        'C32': 'performance/interleaved/paired32.csv',
                        'C33': 'performance/interleaved/paired33.csv'},
 'no_budget': {'R2': 'performance/followup/no_budget.csv',
               'R3': 'performance/repeat/no_budget.csv'},
 'one_target': {'W2': 'performance/windows_2/one_target.csv',
                'W3': 'performance/windows_3/one_target.csv'},
 'order_blocks': {'Initial-B1': 'performance/block1.csv',
                  'Initial-B2': 'performance/block2.csv',
                  'Initial-B3': 'performance/block3.csv',
                  'R1-B1': 'performance/replication/block1.csv',
                  'R1-B2': 'performance/replication/block2.csv',
                  'R1-B3': 'performance/replication/block3.csv',
                  'R1-S1': 'performance/replication/single1.csv',
                  'R1-S2': 'performance/replication/single2.csv',
                  'R1-S3': 'performance/replication/single3.csv'},
 'paired_runs': {'R2': 'performance/followup/paired_runs.csv',
                 'R3': 'performance/repeat/paired_runs.csv'},
 'scale': {'R2': 'performance/followup/scale.csv',
           'Initial': 'performance/scale.csv',
           'R3': 'performance/repeat/scale.csv',
           'R1': 'performance/replication/scale.csv'},
 'sessions': {'R2': 'performance/followup/sessions.csv',
              'Linux': 'sessions.csv',
              'R3': 'performance/repeat/sessions.csv',
              'R1': 'performance/replication/sessions.csv',
              'W1': 'performance/windows_1/sessions.csv',
              'W2': 'performance/windows_2/sessions.csv',
              'W3': 'performance/windows_3/sessions.csv',
              'W4': 'performance/windows_4/sessions.csv'},
 'solver_runs': {'R2': 'performance/followup/solver_runs.csv',
                 'R3': 'performance/repeat/solver_runs.csv'},
 'streams': {'Initial': 'performance/streams.csv',
             'R1': 'performance/replication/streams.csv'}}


def prepare_measurements(a):
    """Separate recorded timings by experimental series."""
    for metric, paths in SERIES.items():
        source = a / "performance/measurements" / (metric + ".csv")
        groups = {name: [] for name in paths}
        with source.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            key, *header = next(reader)
            if key != "source_series":
                raise ValueError(source)
            for series, *values in reader:
                if len(values) != len(header):
                    raise ValueError(source)
                groups[series].append(values)
        for series, path in paths.items():
            dst = a / path
            if not groups[series] or dst.exists():
                raise ValueError(path)
            dst.parent.mkdir(exist_ok=True, parents=True)
            with dst.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(groups[series])


def prepare(where):
    if Path(where).is_absolute() or Path(where).drive:
        raise ValueError('Choose a relative output path.')
    work = (BASE / where).resolve()
    if work.is_relative_to(DISTRIBUTION):
        raise ValueError('Use a new directory outside the distribution.')
    work.mkdir(parents=True, exist_ok=False)
    a = work / 'Analysis'
    source = BASE / 'Analysis'
    topics = ("allocation", "cohorts", "benchmarks", "reporting")
    shutil.copytree(source, a, ignore=lambda root, names: topics if Path(root) == source else ())
    for folder in topics:
        for script in (source / folder).glob("*.py"):
            if (a / script.name).exists():
                raise ValueError("Duplicate script name " + script.name)
            shutil.copyfile(script, a / script.name)
    prepare_measurements(a)
    (a / "models/hashes.json").write_text(json.dumps(ANNUAL_CSV), encoding="utf-8")
    for name, source in json.loads((BASE / 'shared_inputs.json').read_text()).items():
        dst, src = (a / name).resolve(), (a / source).resolve()
        if not dst.is_relative_to(a) or not src.is_relative_to(a) or dst.exists():
            raise ValueError(name)
        dst.parent.mkdir(exist_ok=True, parents=True)
        if name in {"extension/study.py", "extension/linear.py", "stress/linear.py", "study_mode/linear.py"}:
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
        else:
            shutil.copyfile(src, dst)
    return a


def inputs(a, download, input_dir=None):
    for name, (url, checksum) in DATA.items():
        folder = {'OULAD.zip': 'OULAD', 'dataset_2018_hash.zip': 'historical/data'}
        dst = a / folder.get(name, 'data') / name
        dst.parent.mkdir(exist_ok=True)
        if download:
            print('Downloading', name, flush=True)
            with urllib.request.urlopen(url, timeout=180) as response, dst.open('wb') as out:
                shutil.copyfileobj(response, out)
        else:
            folder = input_dir or (DISTRIBUTION.parent if DISTRIBUTION != BASE else BASE) / 'Inputs'
            shutil.copyfile(folder / name, dst)
        with dst.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != checksum:
                raise ValueError('Unexpected file digest for ' + name)
    shutil.copytree(a / 'data', a / 'validation/data')


def run(a, cmd):
    print(cmd, flush=True)
    subprocess.run([sys.executable, '-B', '-u', *cmd.split()], check=True, cwd=a)


def table_five(a, article):
    with (a / 'lottery/comparison.csv').open(newline='') as stream, \
            (article / 'Table_5.csv').open('w', newline='') as target:
        out = csv.writer(target)
        out.writerow(['Intake','Bookings','Expand','Tie','Restrict','Opposite to priority','Two draws opposed'])
        for row in csv.DictReader(stream):
            if row['rule'] == 'uniform':
                term = {'B':'February', 'J':'October'}[row['term']]
                scope = {'all':'Variable', 'matched':'Matched'}[row['scope']]
                names = ('expand', 'tie', 'restrict', 'opposite', 'two_draws_opposed')
                out.writerow([term, scope] + [format(100*float(row['p_'+n]), '.2f') for n in names])


def displays(a):
    scripts = """joint_omissions study_mode_bounds
    study_mode/verify_flows exclude_vg secondary/information
    secondary/challenge operations/scenarios operations/verify
    lottery/bounds lottery/audit_lottery path_check target_audit swap_paths disjoint_pools
    matched_swaps quota_profiles plot_swaps stability threshold_equivalence episodes boundary_check quota_benchmark
    batch_costs session_report secondary/completions secondary/interval_check
    performance_report timing_audit field_report scaling_check comparisons supplement_tables verify_weights repeat_trials decision_tables decision_figures performance_controls measurement_summary control_figures series_results series_figures field_displays joint_displays"""
    for name in scripts.split():
        run(a, name + '.py')
    run(a, 'verify_allocations.py')
    article = a / 'output/article'
    for ext in ['pdf', 'svg']:
        shutil.copyfile(a / ('workloads.' + ext), article / ('Figure_1.' + ext))
        shutil.copyfile(a / ('Figure_4.' + ext), article / ('Figure_4.' + ext))
        shutil.copyfile(a / 'output' / ('eligibility.' + ext), article / ('Figure_6.' + ext))
    table_five(a, article)
    run(a, 'verify_order.py')
    run(a, 'verification_report.py')
    for study in ['bounded_exits','deep_paths','certificate','stopping','verify_stopping','supplement_checks','frontier_report']:
        run(a,study+'.py')
    documents(a)


def documents(a):
    for _ in range(3):
        subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode',
                        '-halt-on-error', '-output-directory=output', 'Supporting_Information.tex'],
                       cwd=a, check=True, stdout=subprocess.DEVNULL)
    shutil.copyfile(a / 'output/Supporting_Information.pdf', a.parent / 'Supporting_Information.pdf')


def timings(a):
    b = a.parent / 'Benchmark'
    b.mkdir()
    for source in a.glob('*.py'):
        shutil.copyfile(source,b/source.name)
    for cmd in ['scale.py','scaling_check.py scale.csv','balanced.py 1','balanced.py 2','balanced.py 3','sessions.py','batch_costs.py --run','paired.py','workload.py stress_trials']:
        run(b, cmd)
    run(a, 'performance_report.py ../Benchmark')
    run(b, 'repeat_trials.py measure')
    run(b, 'controlled_runs.py')
    run(a, 'performance_controls.py ../Benchmark')
    run(a, 'measurement_summary.py ../Benchmark/summary')
    run(b, 'interleaved.py')
    run(a, 'series_results.py ../Benchmark')


def same_csv(x, y):
    return x.read_bytes().replace(b'\r\n', b'\n') == y.read_bytes().replace(b'\r\n', b'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=os.path.relpath(DISTRIBUTION.parent / 'Study_Run', BASE), help='New relative path from this distribution.')
    parser.add_argument('--jobs', type=int, default=1, help='Concurrent fitting processes. Use one on memory-limited hosts.')
    parser.add_argument('--raw', action='store_true', help='Fit all models from the four archives in Inputs/.')
    parser.add_argument('--input-dir', type=Path, help='With --raw, read the four archives from this directory.')
    parser.add_argument('--download', action='store_true', help='With --raw, download directly from Zenodo and UCI.')
    parser.add_argument('--fresh-timings', action='store_true', help='Repeat machine-dependent timing trials separately.')
    args = parser.parse_args()
    if args.input_dir and (args.download or not args.raw):
        parser.error('--input-dir requires --raw without --download')
    if args.download and not args.raw:
        parser.error('--download requires --raw')
    if sys.version_info[:2] != (3, 13) or not __debug__:
        parser.error('Use Python 3.13 with assertions enabled.')
    if not shutil.which('pdflatex'):
        parser.error('Install pdfLaTeX with the packages needed for the supporting information.')
    os.environ.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    a = prepare(args.out)
    if args.raw:
        inputs(a, args.download, args.input_dir)
        fit(a,args.jobs)
        run(a, 'field_study.py')
        for ref in (a / 'field').glob('*.csv'):
            if not same_csv(a / 'output/field' / ref.name, ref):
                raise ValueError('Eligibility replay differs in ' + ref.name)
        for analysis in ('status_replay', 'lottery_replay', 'joint_enumeration', 'verification_replay'):
            run(a,analysis+'.py')
        for ref in (a / 'joint').glob('*.csv'):
            if not same_csv(a / 'output/joint' / ref.name, ref):
                raise ValueError('Joint study differs in ' + ref.name)
        run(a,'adaptive_replay.py')
        run(a,'case_overlap.py')
        for ref in (a / 'frontier').glob('*.csv'):
            if not same_csv(a / 'output/frontier' / ref.name, ref):
                raise ValueError('Adaptive or exit-cap study differs in ' + ref.name)
        for script in ('permissions','saturation','transfer_check','calendar_grid'):
            run(a,script+'.py')
    else:
        run(a,'reproduce.py')
        shutil.copytree(a / 'field', a / 'output/field')
        shutil.copytree(a / 'joint', a / 'output/joint')
        shutil.copytree(a / 'frontier', a / 'output/frontier')
    displays(a)
    if args.fresh_timings:
        timings(a)
    print('Completed. Results in', args.out)


if __name__ == '__main__':
    main()

