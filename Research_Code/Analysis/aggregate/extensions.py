"""Aggregate checks for the UPV extension."""
from inputs import OUTPUT,RESULTS,table_path
from pathlib import Path
import csv,hashlib

def read(f):
    with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def data(f):return read(table_path(RESULTS/f))
def write(name,rows):
    with (OUTPUT/'rows'/ (name+'.tex')).open('w') as f:
        for row in rows: print(' & '.join(map(str,row))+r' \\',file=f)
out=[]
for sample in ['programme','annual_A']:
    pairs={v['spec']:int(v['each_only']) for v in data('transfer/'+sample+'_contrasts.csv') if v['contrast']=='LW-W'}
    for v in data('transfer/'+sample+'_membership.csv'):
        if v['rule']!='as_ranked':continue
        a,b,u,c=map(int,[v[t] for t in ['LW_changed','W_changed','jointly_omitted_students','jointly_omitted_cases']])
        d=a+b-u;r=pairs[v['spec']]
        assert 0<=c<=u<=min(a,b) and u>=max(a-r,b-r) and 0<d<=int(v['seats'])
        assert 2*r+u>=d
        out.append(['Programme' if sample=='programme' else 'Annual A',v['spec'],a,b,u,c,d,f'{100*u/d:.1f}',2*r+u])
assert len(out)==6
write('portreview',out)
prior=read(Path(__file__).with_name('prior_counts.csv'))
key=lambda x:(x['pop'],x['spec'],x['source'])
before={key(x):int(x['hits']) for x in prior}
now={key(x):int(x['hits']) for x in data('main/lists.csv') if x['cv']=='G' and x['seed']=='0' and x['q']=='10'}
assert len(before)==12
rows=[]
for pop in ['all','refit']:
    for spec in ['V10','V26']:
        values=[]
        for tag in ['L','LW','W']:
            k=(pop,spec,tag);values.extend([before[k],now[k]])
        l,L,a,A,w,W=values
        assert (a-l)*(A-L)>0 and (w-l)*(W-L)>0 and (a-w)*(A-W)>0
        rows.append(['Full' if pop=='all' else 'Retained',spec+'/G',*values])
write('oldcounts',rows)
q=[r for r in data('turnover/policies.csv') if r['rule']=='matched_100' and r['seed']=='0']
with (OUTPUT/'priority_sensitivity.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['cohort','set','cv','entrant_gap','displaced_gap','weight_on_retention','weighted_gap'])
    for t in q:
        h,d=int(t['W_minus_LW_in']),int(t['W_minus_LW_out'])
        assert h-d==int(t['W_minus_LW_hits'])
        for weight in [0,0.5,1,2]:
            w.writerow([t['pop'],t['spec'],t['cv'],h,d,weight,h-weight*d])
assert len(q)==16
ref=[x for x in data('turnover/policies.csv') if x['rule']=='as_ranked' and x['seed']=='0']
with (OUTPUT/'overlap_reference.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['cohort','set','cv','expected','observed','ratio'])
    for x in ref:
        expected=int(x['LW_changed'])*int(x['W_changed'])/int(x['seats'])
        u=int(x['jointly_omitted_students'])
        w.writerow([x['pop'],x['spec'],x['cv'],expected,u,u/expected])
assert len(ref)==16
