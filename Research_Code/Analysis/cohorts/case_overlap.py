"""Compare case identities after protecting bookings in the full UPV T10/S design."""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))
import rankings as r

source = r.e.source(Path("data"))
first, second = [r.e.read(y, source[y]) for y in (2021, 2022)]
r.e.prepare(first, second)
d = first.sort_index()
cases = d.event.to_numpy(dtype=int)
groups = d.index.to_numpy()
folds = list(StratifiedGroupKFold(5, shuffle=False).split(d, cases, groups))
orders = {}
for tag, features in r.plan(d).items():
    scores = r.e.predict(d[r.specs["T10"] + features], cases, groups, folds=folds)
    orders[tag] = np.argsort(-scores, kind="stable")

k = (len(d) + 9) // 10
h = (len(d) + 19) // 20
base = set(orders["L"][:k])
m = min(len(set(orders[tag][:k]) - base) for tag in ("LW", "W"))
assert (k, h, m) == (2027, 1014, 405)
protected = set(orders["L"][:h])
positive = set(np.flatnonzero(cases))
out = Path("output/frontier")
out.mkdir(exist_ok=True, parents=True)
with (out / "case_overlap.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["strategy", "ranked_new", "exact_new", "ranked_cases", "exact_cases",
                     "removed", "added", "cases_removed", "cases_added", "cases_common"])
    for tag in ("W", "LW"):
        queue = [i for i in orders[tag] if i not in protected]
        ranked = protected | set(queue[:k - h])
        exact = (protected | set([i for i in queue if i in base][:k - h - m])
                 | set([i for i in queue if i not in base][:m]))
        assert len(ranked) == len(exact) == k and len(exact - base) == m
        assert len(ranked - exact) == abs(len(ranked - base) - m)
        writer.writerow([tag, len(ranked - base), len(exact - base), len(ranked & positive),
                         len(exact & positive), len(ranked - exact), len(exact - ranked),
                         len((ranked - exact) & positive), len((exact - ranked) & positive),
                         len(ranked & exact & positive)])
