"""Exploratory paired comparisons of case counts."""
import pandas as pd
from inputs import OUTPUT, RESULTS, table_path
x = pd.read_csv(table_path(RESULTS/'turnover/commitments.csv'))
keys = ['pop','spec','cv','seed']
assert len(x)==112 and (x.groupby(keys).source.nunique()==2).all()
assert (x.groupby(keys)[['M','seats','first','baseline_cases']].nunique()==1).all().all()
assert (x.matched_hits+x.restored_cases-x.displaced_cases==x.both_hits).all()
t = x.pivot(index=keys,columns='source',values=['natural_hits','protected_hits','matched_hits','both_hits'])
out=[]
detail=[]
for rule,pre,post in [('Free','natural_hits','protected_hits'),('Equal','matched_hits','both_hits')]:
    d=pd.DataFrame({k:t[v].LW-t[v].W for k,v in [('before',pre),('after',post)]}).reset_index()
    d['rule']=rule
    detail.append(d)
    for label,g in [('Reference',d[d.seed==0]),('Shuffled',d[d.seed>0])]:
        a,b=g.before,g.after
        counts=[sum(a*b>0),sum(a*b<0),sum((a==0)&(b!=0)),sum((a!=0)&(b==0)),sum((a==0)&(b==0))]
        assert sum(counts)==len(g) and counts[-1]==0
        out.append([rule,label,len(g)]+counts[:4])
OUTPUT.mkdir(exist_ok=True,parents=True)
pd.concat(detail).to_csv(OUTPUT/'protection_pairs.csv',index=False)
tab=pd.DataFrame(out,columns=['Turnover','Partitions','Pairs','Same leader','Reversal','Tie broken','New tie'])
tab.to_csv(OUTPUT/'leader_transitions.csv',index=False)
z=x.query("seed==0 and source=='LW'").copy()
z['gain']=z.protected_hits-z.baseline_cases
z['family']=z.spec.str[0]
z['fields']=z.spec.str[1:]
pairs=z.pivot(index=['pop','family','cv'],columns='fields',values='gain')
assert pairs.shape==(8,2) and not pairs.isna().any().any()
pairs['difference']=pairs['26']-pairs['10']
pairs.to_csv(OUTPUT/'field_pairs.csv')
(OUTPUT/'rows').mkdir(exist_ok=True)
links=pd.read_csv(OUTPUT/'linked_checks.csv')
links['rule']=links.rule.map({'as_ranked':'Free','matched_100':'Equal'})
paired=pd.concat(detail).query("seed==0").merge(links[keys+['rule','first_joint','first_union']],on=keys+['rule'],validate='one_to_one')
assert len(paired)==32 and (paired.first_joint<=paired.first_union).all()
paired['same_leader']=paired.before*paired.after>0
paired['missed']=paired.first_joint>0
paired.to_csv(OUTPUT/'leader_and_offers.csv',index=False)
for rule in ('Free','Equal'):
    block=paired[(paired.rule==rule)&paired.same_leader]
    assert len(block)==15 and block.missed.sum()==12
    reduced=block[~(block.spec.str.startswith('V') & (block.cv=='G'))]
    print(rule, 'excluding V/G:',int(reduced.missed.sum()),'of',len(reduced))
audit=paired.merge(z[keys+['first']],on=keys,validate='many_to_one')
audit['pct_all_offers']=100*audit.first_joint/audit['first']
assert (audit.first_union<=audit['first']).all()
audit.to_csv(OUTPUT/'leader_and_offers.csv',index=False)
rows=[]
for rule in ['Equal','Free']:
    for pop,label in [('all','Full'),('refit','Retained')]:
        a=audit[(audit.rule==rule)&(audit['pop']==pop)]
        d=a[a.same_leader]
        assert len(a)==8 and d['first'].nunique()==1
        rows.append([rule,label,int(d['first'].iloc[0]),len(d),int(d.missed.sum()),
                     int(d.first_joint.median()),f'{d.pct_all_offers.median():.2f}',
                     f'{int(d.first_joint.min())} to {int(d.first_joint.max())}'])
with (OUTPUT/'rows'/'protection.tex').open('w',encoding='utf-8') as stream:
    for row in rows:print(' & '.join(map(str,row))+r' \\',file=stream)
overall=audit[audit.same_leader].groupby('rule').pct_all_offers.agg(['size','median','min','max'])
assert overall.loc['Equal','size']==15 and round(overall.loc['Equal','median'],2)==0.33
overall.to_csv(OUTPUT/'missed_offer_percentages.csv')
