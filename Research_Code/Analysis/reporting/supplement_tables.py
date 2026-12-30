"""Generate LaTeX rows for allocation, sensitivity, replay and timing tables."""
import csv
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path
from operations.scenarios import bounds, uptake
from secondary.information import make
from secondary.interval_check import entrants
from secondary.rank_check import effective_ranks
from secondary.policy_meaning import groups, policies, summary, rows as policy_rows
from temporal.check import A, P, one
from temporal.continuity import build


def records(name):
    with Path(name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def cell(x):
    if x is None:
        return 'NA'
    s = str(x).replace('%',r'\%').replace('_',r'\_')
    if s.startswith(('+','-')) and s[1:2].isdigit():
        return s.replace('-',r'$-$')
    return s


def emit(name, rows, group_column=None):
    assert rows and all(len(row)==len(rows[0]) for row in rows)
    with Path('output',name+'.tex').open('w',encoding='utf-8') as dest:
        for i, row in enumerate(rows):
            if i and group_column is not None and row[group_column] != rows[i-1][group_column]:
                print(r'\midrule', file=dest)
            print(' & '.join(map(cell,row)),r'\\',file=dest)


def decisions():
    order = 'ABCXYZDEF'
    orig = set('ABCDEF')
    data = []
    for h in ('AB','AE','EF'):
        free = [s for s in order if s not in h][:4]
        ranks = effective_ranks(order,orig,set(h))
        e = sum(x<=6 for x in ranks)
        assert e == len(set(free)-orig)
        data.append([', '.join(h),', '.join(free),*ranks[1:],e,*signed(e,2)])
    emit('calendars', data)
    data = []
    for name,pairs in [('Any pair',combinations('ABEF',2)),('AE or BF',['AE','BF']),('AB or EF',['AB','EF'])]:
        counts = sorted({entrants(order,orig,set(p),6) for p in pairs})
        outcomes = {1:'adds one',2:'no change',3:'removes one'}
        data.append([name,', '.join(map(str,counts)),', '.join(outcomes[k] for k in counts).capitalize()])
    emit('pairs',data)
    labels = {'UPV full T10/S':'Spain, full T10/S at 7%','B':'UK, February at 75%','J':'UK, October at 75%'}
    emit('strict',[[labels[r['sample']],r['reference']+' and '+r['alternative'],r['first_strict']+' to '+r['last_strict'],r['target']] for r in records('secondary/register_intervals.csv')])
    data = []
    pairs,examples = make()
    for label,r in zip(['Spain, T10/S','UK, February','UK, October'],[next(a for a in pairs if a['design']=='all/T10/S/W'),*pairs[-2:]]):
        data.append([label,r['k']-r['held'],r['target'],f"{r['reference']} / {r['alternative']}",f"{r['change_A']:+d} / {r['change_B']:+d}",r['worst_error_floor']])
    emit('information',data)
    for pair,lost in [('AE','C'),('CE','B')]:
        assert next(r for r in examples if r['held']==pair and r['target']==3)['lost']==lost


def signed(e,m):
    return [format(v,'+d') if v else '0' for v in [m-e,max(0,m-e),min(0,m-e)]]


def rules():
    data = []
    for site,r in zip(['Spain','February','October'],records('secondary/register_intervals.csv')):
        for key in ('reference','alternative'):
            e,m=int(r[key]),int(r['target'])
            assert any(x['flexible']==e and x['target']==m for x in policy_rows)
            data.append([site,key.title(),e,m,*signed(e,m)])
    emit('effects',data)
    labels=['5%, ranking-based target','5%, four settings excluded','7%, common share, reference','7%, common share, alternative']
    emit('policies',[[lab]+[' / '.join(map(str,summary(g,v)[:3])) for v in policies] for lab,g in zip(labels,groups)])
    data=[]
    for rule in policies:
        v=[r[rule+'_case_difference'] for r in groups[0] if r[rule]]
        data.append([rule.title(),len(v),sum(z<0 for z in v),v.count(0),sum(z>0 for z in v)])
    emit('changes',data)
    data=[]
    for r in records('lottery/comparison.csv'):
        data.append([{'B':'February','J':'October'}[r['term']],r['scope'],{'uniform':'Equal','active_x2':'Active x2','inactive_x2':'Inactive x2'}[r['rule']]]+['%.2f'%(100*float(r['p_'+k])) for k in ['expand','tie','restrict','opposite','two_draws_opposed']])
    emit('weights',data)


def sensitivity():
    labels=['strict_restriction','strict_expansion','opposite_demonstrated','unresolved','infeasible']
    common=records('secondary/common.csv')
    data=[]
    for pct in range(5,36,5):
        pairs=[Counter(r['guarantee_'+str(pct)] for r in common if r['update']==m) for m in ('LW','W')]
        data.append([str(pct)+'%']+[str(pairs[0][key])+' / '+str(pairs[1][key]) for key in labels])
    emit('common_targets',data)
    out=records('secondary/challenge.csv')
    data=[]
    for omit in ('False','True'):
        for f in ('6','7','8'):
            z=[r for r in out if r['omit']==omit and r['f']==f and r['share']=='20']
            assert len(z) in (16,32)
            data.append(['Baseline' if omit=='False' else 'No annual cover',f+'%']+[sum(r['result']==t for r in z) for t in ('expand','restrict','opposite','tie_at_least_one')])
    emit('challenge',data)
    sel=[r for r in out if r['f']=='7' and r['share']=='20' and r['result']=='opposite' and r['omit']=='False']
    assert len(sel)==4
    data=[]
    for case,a,m,b in [(('Full' if r['pop']=='all' else 'Refit')+' T10/'+r['cv'],int(r['reference']),int(r['target']),int(r['maximum'])) for r in sel]+[('UK February',67,70,98)]:
        data.append([case,a,m,m+1,a+(b-a)//4,a+(b-a)//2,b])
    emit('interior',data)
    for j,subset in enumerate(['all designs','excluding V/G']):
        data=[]
        for f in ('5','7'):
            for r in records('study_mode/summary.csv'):
                if r['subset']==subset and r['f']==f:
                    data.append([f+'%',{'LW':'Addition','W':'Substitution'}[r['proposal']],r['step'].title(),*(r[k] for k in ['count','up','same','down','same_with_turnover']),r['low']+' to '+r['high']])
        assert len(data)==16
        emit('mode'+str(j),data)


def replay():
    emit('horizons',[[x[k] for k in ['term','day','train','train_events','test','test_events','overlap']]+[format(float(x['auc']),'.3f')] for x in P])
    data=[]
    for x in A:
        a=one(A,x['term'],'booking_pct_of_k',int(x['booking_pct_of_k']))
        data.append([a[k] for k in ['term','booking_pct_of_k','initial','released','protected','minimum','maximum','missing_before_protection','flexible_entrants','shift','upper_from_half','constructed_shift','flexible_events','fixed_events']])
    emit('allocations',data)
    audit=build()
    emit('waiting',[[r[z] for z in ['term','booking_pct','original_exits','held','eligible_unbooked','entrants_after','omitted_unbooked']]+[str(r['omitted_pct'])+('%' if r['omitted_pct']!='NA' else '')] for r in audit])
    emit('restored',[[r[z] for z in ['term','booking_pct','restored','entrants_displaced','additional_unbooked_displaced','unbooked_out_before']] for r in audit])


def service():
    def fmt(r):
        if r['status']!='ok':
            return 'Infeasible'
        a,b=r['shift_low'],r['shift_high']
        return '%+d'%a if a==b else '%+d to %+d'%(a,b)
    data=[]
    for n in [-30,-28,-27,0,2,3,10]:
        z=[bounds(350,252,335,3078,e,0,n,70) for e in (67,98)]
        data.append(['%+d'%n,*map(fmt,z),'Yes' if -27<=n<=2 else ('N/A' if n<-28 else 'No')])
    emit('vacancies',data)
    a=uptake()[:81]
    data=[]
    for p,q in [(.4,.8),(.6,.8),(.8,.8),(.8,.6)]:
        group=[r for r in a if r['p_PT']==p and r['p_FT']==q and r['no_show_rate']==.1]
        assert len(group)==3 and group[0]['P']==156
        data.append([f'{p:.0%} / {q:.0%}']+[f"{r['expected']:,.1f} / {r['PT_expected']:.1f}" for r in group])
    emit('attendance',data)


def timings():
    data=[]
    for r in records('session_summary.csv'):
        data.append([f"{int(r['n']):,}",r['method']]+[f"{float(r[k]):.3f}" if r[k] else '--' for k in ['validation_ms','setup_ms','event_loop_ms','10','25','1000','peak_KiB']])
    emit('sessions',data,group_column=0)
    rows=records('batch_timings.csv')
    data=[]
    for p in (4,16,32):
        for mode in ['one','near','span']:
            vals=[str(p),mode.title()]
            for method in ('full','repeat','batch'):
                v=[]
                for i in range(10):
                    a=[float(x['total_ms']) for x in rows if (x['p'],x['mode'],x['method'],x['seed'])==(str(p),mode,method,str(i))]
                    assert len(a)==3
                    v.append(statistics.median(a))
                vals.append(f'{statistics.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]')
            data.append(vals)
    emit('batch',data)


if __name__=='__main__':
    decisions()
    rules()
    sensitivity()
    replay()
    service()
    timings()

