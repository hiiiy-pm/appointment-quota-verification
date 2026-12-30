"""Two-date comparisons and main table inputs."""
from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
obs=root/'observed'
def read(name):
    with (obs/name).open() as h:
        return list(csv.DictReader(h))
status=json.loads((obs/'status.json').read_text())
assert status['complete'] and status['horizon']==120 and status['landmarks']==[20,41] and status['design']=='two_cutoffs'
P=read('performance.csv');A=read('allocations.csv')
assert len(P)==4 and len(A)==10
def one(rows,t,key,val):
    r,=[x for x in rows if x['term']==t and int(x[key])==val]
    return {k:(None if v=='NA' else v if k in ['term','feasible'] else float(v) if k=='auc' else int(float(v))) for k,v in r.items()}
result=[['Start','Booked','Held','Open','Target','Score order','Upper limit','Shift','Shift at limit']]
for t in 'BJ':
    p,q=[one(P,t,'day',d) for d in [20,41]]
    for r in [p,q]:
        assert r['overlap']==0 and r['boundary_ties']==1 and 0<=r['auc']<=1
    for col in ['train','test']:
        assert p[col]-q[col]==p[col+'_events']-q[col+'_events']>=0
    k=(p['test']+9)//10;m=(k+2)//5
    rows=[one(A,t,'booking_pct_of_k',i) for i in range(0,101,25)]
    before=rows[0];anchor=rows[2]
    for r in rows:
        f=r['protected'];e=r['flexible_entrants'];x=r['original_exits'];pct=r['booking_pct_of_k']
        assert (k,m,x)==(r['k'],r['M'],before['original_exits'])
        assert r['initial']==(k*pct+99)//100==f+r['released']
        assert 0<=r['released']<=x<=p['test']-q['test']
        assert x==r['minimum']<=e<=r['maximum']==min(k-f,q['test']-k+x)
        assert 0<=before['flexible_entrants']-e<=f-before['protected']
        assert 0<=r['missing_before_protection']<=f
        ok=x<=m<=r['maximum']
        assert str(ok)==r['feasible'] and r['shift']==(m-e if ok else None)
        assert 0<=r['flexible_events']<=min(k,q['test_events'])
        if ok:assert abs(r['fixed_events']-r['flexible_events'])<=abs(m-e)
        else:assert r['fixed_events'] is None
        u=min(k-f,anchor['flexible_entrants']) if pct>=50 else None
        assert u==r['upper_from_half'] and r['constructed_shift']==(m-u if ok and u is not None else None)
        if pct in [50,75]:
            result.append([t,str(pct)+'%',str(f),str(k-f),str(m),str(e),str(u),format(m-e,'+d').replace('-','−'),format(m-u,'+d').replace('-','−')])
        before=r
    print(t,'cohort exits',p['test']-q['test'],'strict opposite targets for these two registers',rows[3]['flexible_entrants']+1,rows[3]['upper_from_half']-1)
if __name__=='__main__':
    dest=root.parent/'output/article'
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'Table_4.csv').open('w',newline='',encoding='utf-8-sig') as h:csv.writer(h).writerows(result)
