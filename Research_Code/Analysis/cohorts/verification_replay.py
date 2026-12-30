"""Reconstruct coupled lottery bounds and paired verification costs from OULAD."""
from pathlib import Path
import os
from functools import lru_cache
import numpy as np
import pandas as pd
import field_study as f
from verify_order import masses

OUT = Path('output/joint')
OFFSETS = [-5,-3,-1,0,1,3,5]
REPEATS = 20
bounds, costs, replications = [], [], []


def risk(term, early, late, uncertain):
    k = (len(early)+9)//10
    m = (k+2)//5
    original = set(early.index[:k])
    holders = set(early.index[:(3*k+3)//4])
    assert uncertain <= set(late.index)
    assert k-len((original & set(late.index))-uncertain) <= m
    assert m <= min(k-len(holders & set(late.index)), len(set(late.index)-original-uncertain))
    for tag,drop in [('recorded',set()), ('drop_new',uncertain-original),
                     ('drop_old',uncertain & original), ('drop_all',uncertain)]:
        s = late.drop(index=drop)
        vacancies = k-len(holders.intersection(s.index))
        z = s[~s.index.isin(holders)]
        for dec in [-1,4,3,2,1]:
            p = z if dec < 0 else z.round(dec)
            cut = p.iloc[vacancies-1]
            e = len(set(p.index[p>cut])-original)
            size = int(sum(p==cut))
            b = len(set(p.index[p==cut])-original)
            r = vacancies-int(sum(p>cut))
            probs = masses(e,size,b,r,m)
            bounds.append([term,tag,dec,k,m,e,size,b,r,e+max(0,r-size+b),e+min(r,b),
                           *map(float,probs),len(set(z.index[:vacancies])-original)])


def replay(term, early, alt, students, reg, mods):
    n = len(early)
    k = (n+9)//10
    h = (3*k+3)//4
    order = early.index[:h].append(alt.index[~alt.index.isin(early.index[:h])])
    original = order.isin(early.index[:k])
    module = students.loc[order,'code_module'].to_numpy()
    exits = f.dates(reg,students).loc[order].between(21,41).to_numpy()

    def count(drop):
        return int((~original[np.flatnonzero(~drop)[:k]]).sum())

    truth = count(exits)
    for j,design in enumerate(['uniform','holders','cutoff','module']):
        for trial in range(50):
            seed = 94600+1000*int(term=='J')+100*j+trial
            rng = np.random.default_rng(seed)
            pool = [np.arange(n),np.arange(h),np.arange(k-50,k+50),
                    np.flatnonzero(module==mods[trial%len(mods)])][j]
            mask = rng.choice(pool,40,replace=False)
            perm = rng.permutation(40)
            hidden = np.zeros(n,bool)
            hidden[mask] = True
            known = exits & ~hidden
            base = count(known)
            targets = {str(i):base+i for i in OFFSETS}
            targets['fixed'] = (k+2)//5
            flags = [1 << i for i in range(40)]

            @lru_cache(maxsize=None)
            def state(checked):
                unresolved = hidden.copy()
                unresolved[mask[[bool(checked & bit) for bit in flags]]] = False
                removed = exits & ~unresolved
                lo = count(removed | (unresolved & ~original))
                hi = count(removed | (unresolved & original))
                sure = ~(removed | unresolved)
                left = max(0,k-int((original & sure).sum()))
                right = min(k-h+int(removed[:h].sum()),int((~original & sure).sum()))
                live = np.flatnonzero(sure)
                limit = live[k-1] if len(live)>=k else n-1
                assert lo <= truth <= hi
                return lo,hi,left,right,limit

            def checks(seq,target,screen):
                checked = 0
                for step in range(41):
                    lo,hi,left,right,limit = state(checked)
                    feasible = left <= target <= right
                    if feasible and (lo==hi or target<lo or target>hi):
                        assert np.sign(target-truth)==np.sign(target-lo)
                        return step
                    assert step < 40
                    for i in seq:
                        if checked & flags[i]:
                            continue
                        if screen and feasible and mask[i]>limit:
                            continue
                        checked |= flags[i]
                        break
                    else:
                        raise AssertionError('No unresolved candidate could affect the decision')

            priority = np.argsort(mask)
            for label,target in targets.items():
                for policy,sequence in [('random',perm),('priority',priority),('screen',perm)]:
                    costs.append([term,design,trial,label,policy,checks(sequence,target,policy=='screen')])
            for repeat in range(1,REPEATS+1):
                seq = np.random.default_rng(seed+10000*repeat).permutation(40)
                for label,target in targets.items():
                    replications.append([term,design,trial,label,repeat,checks(seq,target,False),
                                         checks(seq,target,True)])
            state.cache_clear()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reg,daily,unknown = f.uk_inputs()
    for term in 'BJ':
        old = '2013'+term
        a = f.membership(reg,old,None,set(),daily)
        mods = sorted(a.code_module.unique())
        b = f.membership(reg,'2014'+term,mods,set(reg.loc[reg.code_presentation==old,'id_student']),daily)
        unc = set(b.reset_index()[f.K].merge(unknown,on=f.K).id_student)
        early = f.rank(a,b,reg,20,mods)[0]
        late = f.rank(f.follow(reg,daily,a,41),f.follow(reg,daily,b,41),reg,41,mods)[0]
        risk(term,early,late,unc)
        students = b.drop(index=unc)
        replay(term,early.drop(index=unc),f.rank(a,students,reg,20,[])[0],students,reg,mods)
        print(term,'complete',flush=True)
    data = pd.DataFrame(bounds,columns='term status decimals k target higher_new group new take low high p_expand p_tie p_restrict kept_order'.split())
    data.to_csv(OUT/'risk.csv',index=False,float_format='%.15g')
    df = pd.DataFrame(costs,columns='term design trial offset policy checks'.split())
    actual = pd.read_csv(OUT/'mask.csv')
    actual['offset'] = actual.target_type.replace({'local':'0'})
    idx = ['term','design','trial','offset','policy']
    old = df[df.policy.ne('screen') & df.offset.isin(['fixed','0'])]
    assert actual.set_index(idx).checks.sort_index().equals(old.set_index(idx).checks.sort_index())
    df.to_csv(OUT/'checks.csv',index=False)
    repeats = pd.DataFrame(replications,columns='term design trial offset repeat random screen'.split())
    repeats.to_csv(OUT/'orders.csv',index=False)
    print(df.groupby(['offset','policy']).checks.mean().unstack())
    print(repeats.groupby(['offset','repeat'])[['random','screen']].mean().groupby('offset').agg(['mean','min','max']))


if __name__=='__main__':
    main()
