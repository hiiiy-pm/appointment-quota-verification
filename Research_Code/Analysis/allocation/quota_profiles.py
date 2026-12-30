"""Exact swap-distance distributions for hypothetical fixed-count booking laws."""
import csv
from collections import Counter
from functools import lru_cache
from math import inf, comb
from pathlib import Path
from matched_swaps import dist

root=Path(__file__).resolve().parent
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

@lru_cache(None)
def poly(ones,twos):
    # Integer coefficients of a product of linear terms.
    assert min(ones,twos)>=0
    a=[1]
    for w in [1]*ones+[2]*twos:
        a.append(0)
        for i in range(len(a)-1,0,-1):
            a[i]+=w*a[i-1]
    return a

def distribution(n,u,s1,s2,t,active,a1,a2,rule):
    def coeff(size,positive):
        assert 0<=positive<=size
        two={'uniform':0,'active_x2':size-positive,'inactive_x2':positive}[rule]
        return poly(size-two,two)
    low=coeff(s2,a2)
    mid=coeff(s1-s2,a1-a2)
    high=coeff(n-s1,active-a1)
    table=Counter()
    for b2,v in enumerate(low):
        for between,w in enumerate(mid):
            b1=b2+between
            if 0<=u-b1<len(high):
                table[dist(n,u,s1,s2,b1,b2,t)]+=v*w*high[u-b1]
    total=sum(table.values())
    assert total==coeff(n,active)[u]
    if rule=='uniform':
        assert total==comb(n,u)
    return table,total

def median(c):
    mass=sum(c.values())
    if mass==0:return ''
    z=0
    for d,w in sorted(c.items()):
        z+=w
        if 2*z>=mass:return d

def calculate(base):
    profiles=read(base/'boundaries.csv')
    reported=read(root/'lottery/returned/exact.csv')
    all_rows=[]
    distribution_rows=[]
    windows=[]
    for term in 'BJ':
        data=[{k:int(v) for k,v in r.items() if k!='term'} for r in profiles if r['term']==term]
        k,A,core,F=[data[0][key] for key in ['k','A','core','F']]
        n=A-core;u=A-F;target=(k+2)//5
        assert [r['M'] for r in data]==list(range(k-A,k-F+1))
        for rule in ('uniform','active_x2','inactive_x2'):
            series=[]
            for r in data:
                m=r['M'];t=A+m-k
                assert r['K0']-r['restored']+r['displaced_old']==r['E']
                table,den=distribution(n,u,r['S1'],r['S2'],t,r['active'],r['active1'],r['active2'],rule)
                row=dict(intake=term,k=k,M=m,change=m-target,rule=rule,N=n,u=u,S1=r['S1'],S2=r['S2'],t=t)
                for tag in ('expand','restrict','tie'):
                    c=Counter()
                    for (sign,first,opp),v in table.items():
                        if tag==sign:c[opp]+=v
                    z=sum(c.values())
                    row[tag]=z/den
                    if tag!='tie':
                        row[tag+'_median']=median(c)
                        row[tag+'_by5']=sum(w for d,w in c.items() if d<=5)/z if z else ''
                assert abs(row['expand']+row['restrict']+row['tie']-1)<1e-14
                if m==target:
                    ref,=[v for v in reported if (v['term'],v['scope'],v['rule'])==(term,'matched',rule)]
                    assert (r['E'],F)==(int(ref['reference_entry']),int(ref['reference_held']))
                    for tag in ('expand','restrict','tie'):
                        assert abs(float(ref['p_'+tag])-row[tag])<1e-14
                    if rule=='uniform':
                        for (sign,f,d),weight in sorted(table.items()):
                            distribution_rows.append(dict(term=term,sign=sign,first_swaps=f,opposite_swaps=d,
                                                          mass=weight,denominator=den,probability=weight/den))
                if series:
                    assert abs(series[-1]['restrict']+row['expand']-1)<1e-14
                series.append(row)
                all_rows.append(row)
            both=[r for r in series if r['expand'] and r['restrict']]
            harder=[r['M'] for r in both if r['expand_median']>r['restrict_median']]
            easier=[r['M'] for r in both if r['expand_median']<r['restrict_median']]
            equal=[r['M'] for r in both if r['expand_median']==r['restrict_median']]
            assert both[0]['M']+len(both)-1==both[-1]['M']
            for r in series:
                for s,other in [('expand','restrict'),('restrict','expand')]:
                    assert (r[s+'_median']=='')==(not r[s])
                    assert (r[s+'_median']==inf)==bool(r[s] and not r[other])
            windows.append(dict(term=term,rule=rule,first=k-A,last=k-F,count=len(data),
                             low=both[0]['M'],high=both[-1]['M'],both=len(both),
                             easier=len(easier),equal=len(equal),harder=len(harder),
                             last_easier=max(easier),first_harder=min(harder)))
    output=root/'output'
    write(output/'target_sweep.csv',all_rows)
    write(output/'quota_windows.csv',windows)
    write(root/'swap_distribution.csv',distribution_rows)
    assert read(output/'inverted.csv')==read(root/'swap_distribution.csv')
    print('Direct versus inverted state weights',len(distribution_rows),'target scenarios',len(all_rows))

if __name__=='__main__':
    fresh=root/'output/ranks'
    calculate(fresh if fresh.is_dir() else root/'evidence')

