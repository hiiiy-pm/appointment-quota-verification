"""Bounds on joint omissions for fixed allocation rules."""
from pathlib import Path
import csv

root = Path(__file__).resolve().parent
with (root / 'results/turnover/policies.csv').open(encoding='utf-8-sig') as f:
    data = list(csv.DictReader(f))
summary = []
for ref, count in [(True,16),(False,40)]:
    for rule in ['as_ranked','matched_100','at_most_5pct_seats']:
        rows = [x for x in data if (int(x['seed']) == 0) == ref and x['rule'] == rule]
        assert len(rows) == len({(x['pop'],x['spec'],x['cv'],x['seed']) for x in rows}) == count
        for x in rows:
            a,b = int(x['LW_changed']),int(x['W_changed'])
            assert 0 <= int(x['jointly_omitted_cases']) <= int(x['jointly_omitted_students']) <= min(a,b)
            if rule=='at_most_5pct_seats':
                assert max(a,b) <= int(x['seats'])//20
            if rule=='matched_100':
                assert a==b
        stats = [fun(int(x['jointly_omitted_'+col]) for x in rows) for col in ('students','cases') for fun in (min,max)]
        summary.append(['reference' if ref else 'shuffled',rule,count,*stats])
assert [x[3:] for x in summary]==[[125,572,41,154],[92,483,31,119],[29,62,1,19],[264,573,75,147],[221,490,57,127],[28,66,2,15]]
if __name__ == '__main__':
    (root/'output').mkdir(exist_ok=True)
    with (root/'output/joint_omissions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['design','rule','settings','min_students','max_students','min_cases','max_cases'])
        w.writerows(summary)
    print('Verified six sets of ranges for RQ2.')
