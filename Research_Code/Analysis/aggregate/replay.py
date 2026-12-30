"""Check all returned policy counts and export Tables F.10 and F.11."""
from inputs import ROOT, OUTPUT, RESULTS
import pandas as pd
import json
p=ROOT/'replay'
s=json.loads((p/'status.json').read_text())
assert s['success'] and all(v['matched'] for v in s['steps'].values())
obs=ROOT/'extension'/'observed'
ukref=pd.read_csv(obs/'external.csv').set_index('term')
ukold=pd.read_csv(ROOT/'crosscheck'/'OULAD.csv').set_index(['term','rule'])
later=pd.read_csv(obs/'later.csv').set_index('spec')
annual=pd.read_csv(RESULTS/'transfer'/'annual_A_membership.csv').set_index(['spec','rule'])
def fmt(x):
    return 'NA' if pd.isna(x) else str(int(x))
def make(name,stem):
    d=pd.read_csv(p/(name+'.csv'))
    uk=name=='OULAD'
    assert len(d)==s['steps'][name]['rows']==(6 if uk else 16)
    assert not d.duplicated(['design','term' if uk else 'spec','rule']).any()
    rows=[]
    for v in d.itertuples():
        assert v.seats==(v.n+9)//10 and v.offers==(v.n+19)//20
        assert v.open_slots==v.seats-v.offers and v.shortfall==max(0,v.original_M-v.open_slots)
        assert v.feasible==(v.rule!='equal' or not v.shortfall)
        assert v.offer_union+v.offer_joint==v.add_lost+v.sub_lost
        assert 0<=v.offer_joint<=min(v.add_lost,v.sub_lost)<=max(v.add_lost,v.sub_lost)<=v.offer_union<=v.offers
        assert v.offer_joint<=v.joint<=v.affected and v.offer_union-v.offer_joint<=v.affected-v.joint
        assert v.rule in ('ranked','equal','feasible_cap')
        target=min(v.open_slots,v.original_M) if v.rule=='feasible_cap' else v.original_M
        if v.rule!='ranked': assert v.affected+v.joint==2*target
        rank=v.rule=='ranked'
        oldrule='as_ranked' if rank else 'matched_100'
        initial='ranked_' if rank else 'equal_'
        missing=v.design=='membership_only'
        if uk:
            r=ukref.loc[v.term]
            assert v.original_M==r.equal_a and v.base_cases==r.L_hits
            if v.rule!='feasible_cap':
                z=ukold.loc[v.term,oldrule]
                assert (v.joint,v.affected,v.both_cases,v.one_cases)==(z.U,z.U+z.S,z.u,z.s)
        elif missing:
            r=later.loc[v.spec]
            assert v.original_M==r.equal_a and v.affected==r[initial+'at_risk'] and v.joint==r[initial+'both_omit']
        else:
            assert v.design=='annual_A'
            r=annual.loc[v.spec,oldrule]
            assert v.base_cases==r.baseline_cases and v.joint==r.jointly_omitted_students
            assert v.affected+v.joint==r.W_changed+r.LW_changed and v.original_M==min(r.W_changed,r.LW_changed)
            assert v.both_cases==r.jointly_omitted_cases and 2*v.both_cases+v.one_cases==r.W_out+r.LW_out
        assert all(pd.isna(x)==missing for x in (v.base_cases,v.one_cases,v.both_cases))
        for tag,src in [('add','LW'),('sub','W')]:
            m,g,b,l=[getattr(v,tag+'_'+k) for k in ('changes','gain','protection_delta','lost')]
            assert pd.isna(m)==(not v.feasible)
            assert pd.isna(g)==pd.isna(b)==(missing or not v.feasible)
            if not v.feasible:continue
            assert 0<=m<=v.open_slots and (rank or m==target)
            if missing:continue
            assert abs(b)<=l and abs(g)<=m and 0<=v.base_cases+g<=v.seats
            if not uk:assert v.base_cases+g-b==r[src+'_hits']
            if uk and rank:assert v.base_cases+g-b==r['plus_hits' if tag=='add' else 'sub_hits']
        rule={'ranked':'Free','equal':'Equal','feasible_cap':'Reduced'}[v.rule]
        a=[v.term,rule,str(target) if not rank else '--'] if uk else ['List' if missing else 'A',v.spec,rule]
        nums=[v.offer_joint,v.offer_union,v.add_changes,v.sub_changes,v.add_gain,v.sub_gain,v.add_protection_delta,v.sub_protection_delta]
        rows.append(' & '.join(a+list(map(fmt,nums)))+r' \\')
    (OUTPUT/'rows'/(stem+'.tex')).write_text('\n'.join(rows)+'\n')
make('OULAD','ukreplay')
make('UPV','upvreplay')
