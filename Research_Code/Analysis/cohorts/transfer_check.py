"""Evaluate the fixed scoring and booking rules on CCC-only participants."""
from pathlib import Path
from temporal.run import K,load,rank,snapshot
from module_replay import save
from math import inf
from swap_paths import entry,plan,replay
from seat_model import seat_cost
from disjoint_pools import local

def grids(reg,daily):
    other=set(reg.loc[reg.code_module!='CCC','id_student'])
    prior=set()
    for term in 'BJ':
        old,new='2013'+term,'2014'+term
        a=snapshot(reg,daily,old,20,None,set())
        mods=sorted(a.code_module.unique())
        assert 'CCC' not in mods
        b=snapshot(reg,daily,new,20,['CCC'],other|prior)
        assert set(b.index).isdisjoint(other|prior)
        prior.update(reg.loc[reg.code_presentation==new,'id_student'])
        def later(x):
            sub=reg.merge(x.reset_index()[K],on=K,validate='one_to_one')
            return snapshot(sub,daily,x.code_presentation.iloc[0],41,None,set())
        early,_=rank(a,b,reg,20,mods)
        late,_=rank(later(a),later(b),reg,41,mods)
        assert set(late.index)<=set(early.index)
        for rate in (5,10,15):
            k=(len(early)*rate+99)//100
            m=(k+2)//5
            orig=set(early.index[:k])
            held=set(early.index[:(3*k+3)//4])
            for core in (25,50,75):
                locked=set(early.index[:(core*k+99)//100])
                s=''.join('C' if i in locked else 'H' if i in held else 'O' if i in orig else 'N' for i in late.index)
                row=local((s,k))
                e=entry(s,k)
                possible=[q for q,d in row.items() if d!=inf]
                costs=[]
                for q in (m-1,m,m+1):
                    d=row.get(q,inf)
                    assert seat_cost([(s,k)],q)==d
                    status,path=plan([(s,k)],q)
                    if path is not None:
                        assert len(path)==d and replay([(s,k)],path)[-1]==q
                    else:assert d==inf
                    costs.append(d)
                yield dict(term=term,early=len(early),late=len(late),rate=rate,core=core,k=k,
                           held=s.count('C')+s.count('H'),locked=s.count('C'),M=m,E=e,
                           lo=min(row),hi=max(row),minimum=min(possible),maximum=max(possible),
                           down=costs[0],tie=costs[1],up=costs[2])
if __name__=='__main__':
    rows=list(grids(*load(Path('OULAD'))))
    save(Path('output/ranks/transfer_check.csv'),rows)
    print('Checked',len(rows)*3,'targets')

