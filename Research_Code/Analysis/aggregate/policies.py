"""Tables for replacement rules, protected membership and portability."""
import csv
from pathlib import Path

from inputs import table_path
from plots import save_figure
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
(OUT / "rows").mkdir(exist_ok=True, parents=True)


def read(name):
    with table_path(ROOT / "results" / (name + ".csv")).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def key(r):
    return r["pop"], r["spec"], r["cv"]


def group(k):
    return ["Full" if k[0] == "all" else "Retained", "/".join(k[1:])]


def emit(name, rows, split=8):
    lines = []
    for i, row in enumerate(rows):
        if i == split:
            lines.append(r"\midrule")
        lines.append(" & ".join(map(str, row)) + r"\\")
    (OUT / "rows" / (name + ".tex")).write_text("\n".join(lines)+"\n", encoding="utf-8")


def signed(n):
    return f"\u0024{int(n):+d}\u0024" if int(n) else "0"


def span(seq):
    return signed(min(seq)) + " to " + signed(max(seq))


def counts(seq):
    return "/".join(str(sum((x > 0) - (x < 0) == j for x in seq)) for j in [1,0,-1])


def limits(k, metric):
    v = ci[k, metric]
    low, high = [float(v[f]) for f in ["low", "high"]]
    return signed(v["estimate"]) + f" [{low:g}, {high:g}]"


p = {(key(r), int(r["seed"]), r["rule"]): r for r in read("turnover/policies")}
ci = {(key(r), r["metric"]): r for r in read("turnover/intervals")}
keys = [key(r) for r in read("cells")]
assert len(p) == 560 and len(keys) == 16 and len(ci) == 80
for (k, seed, rule), v in p.items():
    for tag in ("LW", "W"):
        assert int(v[tag+"_hits"]) == int(v["baseline_cases"])+int(v[tag+"_in"])-int(v[tag+"_out"])
    assert int(v["jointly_omitted_cases"]) <= int(v["jointly_omitted_students"])
    assert int(v["W_minus_LW_in"])-int(v["W_minus_LW_out"]) == int(v["W_minus_LW_hits"])
stats, runs = [], []
for k in keys:
    a, b = (p[k,0,f] for f in ["as_ranked","matched_100"])
    assert int(a["LW_changed"]) < int(a["W_changed"])
    assert b["LW_changed"] == b["W_changed"] == a["LW_changed"]
    assert all(a[t] == b[t] for t in ["LW_in","LW_out","LW_hits"])
    stats.append([*group(k), b["LW_changed"], limits(k,"raw_entrants"),
                  limits(k,"matched_entrants"), limits(k,"matched_total"),
                  a["jointly_omitted_students"]+"/"+a["jointly_omitted_cases"],
                  b["jointly_omitted_students"]+"/"+b["jointly_omitted_cases"],
                  signed(int(a["W_hits"])-int(b["W_hits"]))])
    if (k,1,"as_ranked") in p:
        def diff(rule, field):
            return [int(p[k,i,rule]["W_minus_LW_"+field]) for i in range(1,11)]
        raw, matched = [diff(rule, "in") for rule in ("as_ranked","matched_100")]
        net = diff("matched_100","hits")
        runs.append([*group(k), signed(a["W_minus_LW_in"]), signed(b["W_minus_LW_in"]),
                     counts(raw), span(raw), counts(matched), span(matched), counts(net), span(net)])
emit("limits", stats)
emit("shuffled", runs)
budget = []
for rule, label in [("matched_50","Half M"),("matched_75","Three quarters M"),("matched_100","M")] + [
    (f"{rule}_{pct}pct_seats", label+" "+str(pct)+r"\%") for pct in (5,10,15)
    for rule,label in [("fixed","Exactly"),("at_most","At most")]]:
    sub = [p[k,0,rule] for k in keys]
    ent, tot = [[int(v["W_minus_LW_"+s]) for v in sub] for s in ("in","hits")]
    n = sum(v["LW_changed"] != v["W_changed"] for v in sub)
    budget.append([label,n,counts(ent),span(ent),counts(tot),span(tot)])
emit("budgets", budget, 3)


overlap = {(key(r),r["comparison"]):r for r in read("direct/overlap")}
population = {key(r):int(r["n"]) for r in read("main/performance")}
audit = []
for k in keys:
    v = p[k,0,"as_ranked"]
    n = population[k]
    size, a, b, x = [int(v[f]) for f in ("seats","LW_changed","W_changed","jointly_omitted_students")]
    d = int(overlap[k,"combined_vs_wifi"]["changed"])
    low = max(0,a+b-size,a-d,b-d)
    high = min(a,b,a+b-d,n-size-d)
    assert low <= x <= high
    for u in range(low-1, high+2):
        cells = [size-a-b+u,b-u,a-u,u,a+b-d-u,d-b+u,d-a+u,n-size-d-u]
        assert (min(cells)>=0) == (low<=u<=high) and sum(cells) == n
        assert [sum(cells[i] for i in group_ids) for group_ids in
                [(0,1,2,3),(0,1,4,5),(0,2,4,6)]] == [size]*3
    audit.append([*group(k),size,a,b,d,low,high,x,x+2*d])
emit("workload",audit)

stages = {(key(r), r["second_source"]): r for r in read("direct/second_round")}
locked = {(key(r), int(r["seed"]), r["source"]): r for r in read("turnover/commitments")}
assert len(locked) == 112
f3, protected = [], []
for (k, seed, tag), v in locked.items():
    assert int(v["both_hits"])-int(v["matched_hits"]) == int(v["restored_cases"])-int(v["displaced_cases"])
    assert v["matched_hits"] == p[k,seed,"matched_100"][tag+"_hits"]
    assert v["natural_hits"] == p[k,seed,"as_ranked"][tag+"_hits"]
    if not seed:
        z = stages[k,tag]
        assert v["first"] == z["first_seats"] and v["first_hits"] == z["first_cases"]
        assert int(v["protected_hits"]) == int(z["first_cases"])+int(z["next_cases"])
for k in keys:
    record = [*group(k), p[k,0,"matched_100"]["LW_changed"]]
    chart = list(k)
    for tag in ["LW","W"]:
        v = locked[k,0,tag]
        delta = int(v["both_hits"])-int(v["matched_hits"])
        record.extend([v["natural_lost"],v["matched_lost"],v["restored_cases"],
                       v["displaced_cases"],signed(delta)])
        chart.extend([int(v["matched_lost"]),delta])
    protected.append(record)
    f3.append(chart)
emit("commitments", protected)
with (OUT / "before_protection.csv").open("w", newline="") as h:
    w = csv.writer(h)
    w.writerow("pop spec cv LW_lost LW_change W_lost W_change".split())
    w.writerows(f3)

transfer = []
for sample, label in [("programme","Programme"),("annual_A","Annual A")]:
    rows = read("transfer/"+sample+"_membership")
    for spec in dict.fromkeys(v["spec"] for v in rows):
        a, b = [next(r for r in rows if r["spec"] == spec and r["rule"] == q)
                for q in ("as_ranked","matched_100")]
        transfer.append([label,spec,a["LW_changed"],a["W_changed"],b["W_changed"],
                         signed(a["W_minus_LW_in"]),signed(b["W_minus_LW_in"]),
                         signed(a["W_minus_LW_hits"]),signed(b["W_minus_LW_hits"]),
                         b["jointly_omitted_students"]+"/"+b["jointly_omitted_cases"]])
emit("portability", transfer, 2)
labels = {(int(r["main_case"]),int(r["annual_A"])):int(r["students"]) for r in read("transfer/labels")}
assert sum(labels.values()) == 20264 and labels[1,1]+labels[1,0] == 3003
emit("targets",[[label,labels[i,1],labels[i,0],labels[i,1]+labels[i,0]]
                for i,label in [(1,"Case"),(0,"Other")]] +
                [["Total",labels[1,1]+labels[0,1],labels[1,0]+labels[0,0],sum(labels.values())]],2)

monthly = []
ties = {(r["registration"], r["sample"], r["spec"], r["rule"]):r for r in read("monthly/ties")}
for v in read("monthly/membership"):
    r = ties[v["registration"], v["sample"], v["spec"], v["rule"]]
    monthly.append(["Full" if v["sample"]=="all" else "Retained",v["spec"],v["registration"].capitalize() if v["registration"]=="none" else "T10",
                    "Ranked" if v["rule"]=="as_ranked" else "Equal",
                    v["LW_changed"],v["W_changed"],signed(v["W_minus_LW_in"]),
                    span([int(r[f]) for f in ["entrants_min","entrants_max"]]),
                    signed(v["W_minus_LW_hits"]),
                    span([int(r[f]) for f in ["total_min","total_max"]]),
                    v["jointly_omitted_students"]+"/"+v["jointly_omitted_cases"]])
emit("monthly", monthly, 8)

fields = read("main/fields")
groups = {k: [r["field"] for r in fields if r["block"] == k] for k in ("L","W","T10","T26","V10","V26")}
assert [len(q) for q in groups.values()] == [48,5,10,26,10,26]
assert sum(c.endswith("_coverage") for c in groups["L"]) == 8
emit("timing", [
    ["LMS activity (40)", "Sep--Dec counts", "Yes", "Yes"],
    ["Wi-Fi (5)", "Sep--Dec counts", "Yes", "Yes"],
    ["LMS coverage (8)", "Annual course denominator", "Yes", "No"],
    ["Entry and history (8)", "Earlier years or entry", "Yes", "T10 only"],
    ["V flags or T codes (2)", "Annual extract", "Yes", "T codes only"],
    ["Load (16)", "Annual extract", "26 only", "No"],
    ["Course leave dates", "Through December", "Cohort only", "Cohort only"],
    ["Credits and later absence", "Year-end and next file", "Outcome only", "Outcome only"],
    ["Study mode", "Annual extract", "Subgroups only", "No"],
    ["Annual A code", "Annual extract", "Separate outcome", "No"]
],6)

