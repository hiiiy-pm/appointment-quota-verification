from pathlib import Path
from inputs import table_path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results"
o = (
    pd.read_csv(table_path(D / "direct/overlap.csv"))
    .query('comparison=="combined_vs_wifi"')
    .set_index(["pop", "spec", "cv"])
)
l = (
    pd.read_csv(table_path(D / "main/lists.csv"))
    .query("seed==0 and q==10")
    .set_index(["pop", "spec", "cv", "source"])
)
out = D.parent / "output"
out.mkdir(parents=True, exist_ok=True)
records = []
for pop in ["all", "refit"]:
    for s in ["V10", "T10", "V26", "T26"]:
        for c in "GS":
            key = pop, s, c
            t = o.loc[key]
            a = int(t.cases_out)
            b = int(t.cases_in)
            common = int(l.loc[key + ("W",)].hits) - a
            assert common == l.loc[key + ("LW",)].hits - b and 0 <= common <= t.common
            records.append([*key, common, a, b, a + b, b - a, int(2 * t.changed)])
df = pd.DataFrame(
    records,
    columns="pop spec cv shared_cases wifi_exclusive_cases combined_exclusive_cases either_exclusive_cases net_cases exclusive_students".split(),
)
assert len(df) == 16 and df.either_exclusive_cases.agg(["min", "max"]).tolist() == [147, 225]
df.to_csv(out / "exclusive.csv", index=False)
