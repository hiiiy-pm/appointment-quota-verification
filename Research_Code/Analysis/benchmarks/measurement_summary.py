"""Keep wall-clock rankings and solver deadlines separate from exact results."""
from pathlib import Path
import sys
import pandas as pd


def summarize(folder):
    d = pd.read_csv(folder / 'series_contrasts.csv', float_precision='round_trip')
    rows = []
    for (n, task), group in d.groupby(['n', 'task']):
        observed = []
        retained = set()
        for series, data in group.groupby('series', sort=False):
            assert data.minimum.nunique() == 1
            first = {data.minimum.iloc[0]} | set(data.loc[data.gap_us.eq(0), 'other'])
            possible = first | set(data.loc[data.lo.le(0), 'other'])
            observed.append(first)
            retained |= possible
        common = set.intersection(*observed)
        unique = len(retained) == 1
        label = 'separated' if unique else ('no common minimum' if not common else 'unresolved')
        rows.append([n, task, len(observed), label, ', '.join(sorted(common)), ', '.join(sorted(retained))])
    assert len(rows)==33
    stats = pd.DataFrame(rows, columns='n task series screening common_minimum retained'.split())
    stats.to_csv(folder / 'timing_resolution.csv',index=False)
    x = pd.read_csv(folder / 'solver_series.csv',float_precision='round_trip')
    idx = ['p','n','seed','start','target']
    assert x.groupby(idx).optimum.nunique().eq(1).all()
    assert len(x.groupby(idx)) == 45
    assert (x.proved == x.status.eq('optimal')).all()
    assert x.loc[x.proved,'match'].all()
    assert x.loc[x.cost.notna(),'cost'].ge(x.loc[x.cost.notna(),'optimum']).all()
    rows = []
    for series,g in x.groupby('series',sort=False):
        assert not g.duplicated(idx).any() and len(g)==45
        rows.append([series,len(g),g.proved.sum(),(g.proved & g.solve.le(5000)).sum(),
                     (g.proved & g.total.le(5000)).sum(),g.match.sum(),(g.match & ~g.proved).sum(),
                     g.cost.gt(g.optimum).sum(),g.cost.isna().sum(),int(g.optimum.sum())])
    cols = 'series cases optimal_status call_by_5s total_by_5s minimum_path minimum_at_limit longer no_path dp_sum'
    report = pd.DataFrame(rows, columns=cols.split())
    report.to_csv(folder / 'solver_endpoints.csv',index=False)
    print('Descriptive timing screen across series', stats.screening.value_counts().to_dict())
    print(report.to_string(index=False))


if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else Path('output'))
