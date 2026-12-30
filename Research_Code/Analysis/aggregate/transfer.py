from pathlib import Path
from inputs import table_path
import csv

p = (Path(__file__).resolve().parents[1] / "results") / "transfer"


def rows(name):
    return list(csv.DictReader(table_path(p / (name + ".csv")).open()))

for task, n in [("programme", 6), ("annual_A", 12)]:
    m = {(r["spec"], r["source"]): r for r in rows(task + "_metrics")}
    contrasts = rows(task + "_contrasts")
    assert len(m) == len(contrasts) == n
    for r in contrasts:
        i, j = [m[r["spec"], x] for x in r["contrast"].split("-")]
        a, b = [int(r[x + "_only_cases"]) for x in ("first", "second")]
        assert int(i["hits"]) - a == int(j["hits"]) - b
        assert a + b == int(r["exclusive_cases"]) and a - b == int(r["net"])
        assert int(r["shared"]) + int(r["each_only"]) == int(i["seats"]) == int(j["seats"])
table_rows = {"transfer_metrics": [], "transfer_pairs": []}
for task, label, designs in [
    ("programme", "Programme", ["V10", "V26"]),
    ("annual_A", "Year (A)", ["V10", "T10", "V26", "T26"]),
]:
    metrics = {(v["spec"], v["source"]): v for v in rows(task + "_metrics")}
    pairs = {(v["spec"], v["contrast"]): v for v in rows(task + "_contrasts")}
    if task == "annual_A":
        for lines in table_rows.values():
            lines.append(r"\midrule")
    for i, spec in enumerate(designs):
        heading = [label if i == 0 else "", spec]
        performance = heading.copy()
        for source in ("L", "W", "LW"):
            v = metrics[spec, source]
            performance.extend([format(float(v["auc"]), ".4f").removeprefix("0"), v["hits"]])
        counts = heading.copy()
        for contrast in ("LW-W", "LW-L", "W-L"):
            pair = pairs[spec, contrast]
            counts.extend([pair["first_only_cases"], pair["second_only_cases"]])
        for name, values in [("transfer_metrics", performance), ("transfer_pairs", counts)]:
            table_rows[name].append(" & ".join(values).lstrip() + r"\\")
rows_dir = p.parents[1] / "output" / "rows"
rows_dir.mkdir(parents=True, exist_ok=True)
for name, lines in table_rows.items():
    (rows_dir / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")
