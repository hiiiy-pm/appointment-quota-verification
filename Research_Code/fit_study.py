"""Model fitting and checks against the study estimates."""
import csv
import sys
import time
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import zipfile
from Analysis.aggregate.inputs import MODELS, MODEL_CHECKS

def study_inputs(a):
    """Compare independent cohort fits with their reference tables."""
    from pandas import read_csv, testing
    sources = {
        'extension/External_Analysis.zip': ('extension/observed', ['external','later','history']),
        'output/crosscheck/Cross_Tabulations.zip': ('crosscheck', ['UPV','OULAD']),
        'output/replay/Cohort_Replay.zip': ('replay', ['UPV','OULAD']),
        'validation/Policy_Validation.zip': ('validation/observed', ['point','intervals','paired_fields','grid']),
        'study_mode/Study_Mode.zip': ('study_mode', ['flows']),
        'temporal/Temporal.zip': ('temporal/observed', ['performance','allocations']),
        'lottery/Lottery.zip': ('lottery/returned', ['exact']),
    }
    def use(reference, estimates):
        testing.assert_frame_equal(read_csv(reference), read_csv(estimates),
                                   check_dtype=False, rtol=1e-10, atol=1e-10)
    for filename, (folder, tables) in sources.items():
        with zipfile.ZipFile(a/filename) as archive:
            status=json.loads(archive.read('status.json'))
            if not status.get('success',status.get('complete',False)) or status.get('warnings'):
                raise ValueError('Incomplete cohort estimates for '+folder)
            for name in tables:
                with archive.open(name+'.csv') as stream:
                    use(a/folder/(name+'.csv'),stream)
    use(a/'stress/stress_results.csv',a/'output/stress/stress_results.csv')
    for filename in ('models.csv','metrics.csv','lists.csv','grid.csv'):
        use(a/'historical/observed'/filename,a/'output/historical'/filename)
    if json.loads((a/'historical/observed/paired_audit.json').read_bytes()) != json.loads((a/'output/historical/paired_audit.json').read_bytes()):
        raise ValueError('Historical paired estimates differ.')


def fit(a,jobs):
    if not 1 <= jobs <= 16:
        raise ValueError('Use between 1 and 16 concurrent processes')
    out=a/'output'
    (out/'rows').mkdir(parents=True,exist_ok=True)
    log=out/'logs'
    log.mkdir()
    def invoke(name,args,cwd=a):
        msg=log/(name+'.log')
        print('Starting',name,time.ctime(),flush=True)
        with msg.open('w',encoding='utf-8') as h:
            result=subprocess.run([sys.executable,'-B','-u',*args.split()],cwd=cwd,
                                  stdout=h,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Failed at '+name+'. Inspect output/logs/'+msg.name)
        print('Completed',name,time.ctime(),flush=True)
    def audit(key):
        work=out/key
        shutil.copytree(a/'extension/ref',work/'ref')
        for p in (a/'extension').glob('*.py'):
            shutil.copyfile(p,work/p.name)
        for p in (a/'extension/hashes.json',a/key/'audit.py'):
            shutil.copyfile(p,work/p.name)
        refs=['extension/observed/external.csv']
        if key=='crosscheck':
            invoke('outcome_review','aggregate/outcome_review.py')
            refs+=['results/turnover/commitments.csv','output/review_outcomes.csv','output/external_identification.csv']
        else:
            refs+=['extension/observed/later.csv','crosscheck/OULAD.csv',
                   'results/transfer/annual_A_metrics.csv','results/transfer/annual_A_membership.csv']
        for item in refs:
            shutil.copyfile(a/item,work/'ref'/item.split('/')[-1])
        invoke(key,'audit.py ../../data ../../OULAD',work)
    groups=['all_S','all_G','refit_S','refit_G']
    stress=out/'stress'
    shutil.copytree(a/'stress',stress,ignore=shutil.ignore_patterns('stress_results.csv','policy_contrasts.csv'))
    parts=min(jobs,3)
    def task(name):
        if name.startswith('part'):
            return invoke(name,'models/fit_part.py '+name[4:]+' '+str(parts))
        if name in MODELS:
            for step in MODEL_CHECKS.get(name, ()):
                invoke(step, 'aggregate/'+step+'.py --fitted')
            return invoke(name,'models/'+name+'.py')
        if name in ('crosscheck','replay'):
            return audit(name)
        if name in groups:
            return invoke(name,'stress.py ../../data '+name,stress)
        if name=='lottery':
            return invoke(name,'exact.py ../OULAD',a/name)
        if name=='temporal':
            return invoke(name,'run.py ../OULAD',a/name)
        cmd={'historical':'historical/fit.py','validation':'validation/run.py',
             'study_mode':'study_mode/audit.py data','extension':'extension/verify.py data OULAD',
             'module_replay':'module_replay.py'}
        return invoke(name,cmd[name])
    queue=['validation']+['part'+str(i) for i in range(parts)]+[
        'all_S','all_G','extension','study_mode','crosscheck','refit_G','refit_S',
        'historical','monthly','sensitivity','transfer','context','window',
        'temporal','lottery','replay','module_replay']
    done=set()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        running={}
        while queue or running:
            while queue and len(running)<jobs:
                name=queue.pop(0)
                running[pool.submit(task,name)]=name
                time.sleep(1)
            finished,_=wait(running,return_when=FIRST_COMPLETED)
            for f in finished:
                name=running.pop(f)
                f.result()
                done.add(name)
                if name.startswith('part') and all('part'+str(i) in done for i in range(parts)):
                    queue.insert(0,'rankings')
                if name=='rankings':
                    queue[:0]=['turnover','direct','simultaneous']
                if name=='direct':
                    queue.insert(0,'continuity')
    assert set(MODELS)<=done
    rows=[]
    for group in groups:
        with (stress/('stress_'+group+'.csv')).open(encoding='utf-8-sig', newline='') as f:
            data=list(csv.reader(f))
        assert len(data)==27
        if rows:
            assert rows[0]==data[0]
        else:
            rows.append(data[0])
        rows.extend(data[1:])
    with (stress/'stress_results.csv').open('w',newline='',encoding='utf-8') as fp:
        csv.writer(fp).writerows(rows)
    study_inputs(a)
    invoke('aggregate','reproduce.py --check-refit --strict')

