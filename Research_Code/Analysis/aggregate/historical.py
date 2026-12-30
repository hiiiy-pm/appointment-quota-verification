"""Compare reconstructed scores to archived summaries and vary four grouped settings."""

import json
import sys

import numpy as np
import pandas as pd
from inputs import OUTPUT, RESULTS, ROOT, table_path

REF = ROOT / "historical" / "observed"
FOLDER = OUTPUT / "historical" if sys.argv[1:] == ["--fitted"] else REF
KEY = ["pop", "spec", "cv", "q", "f"]
INDEX = ["pop", "spec", "source"]
LABELS = {"all": "Full", "refit": "Retained"}


def emit(name, rows):
    with (OUTPUT / "rows" / (name + ".tex")).open("w", encoding="utf-8") as f:
        for row in rows:
            print(" & ".join(map(str, row)) + r" \\", file=f)


def model_table():
    prior = pd.read_csv(ROOT / "extension/ref/prior.csv").set_index(INDEX)
    estimates = (
        pd.read_csv(table_path(RESULTS / "main/performance.csv"))
        .query("cv=='G' and seed==0")
        .set_index(INDEX)
    )
    lists = (
        pd.read_csv(table_path(RESULTS / "main/lists.csv"))
        .query("cv=='G' and seed==0 and q==10")
        .set_index(INDEX)
    )
    details = pd.read_csv(FOLDER / "models.csv").set_index(INDEX)
    audit = json.loads((FOLDER / "paired_audit.json").read_text(encoding="utf-8"))
    assert audit == json.loads((REF / "paired_audit.json").read_text(encoding="utf-8"))
    assert (
        details.index.is_unique
        and set(details.index) == set(prior.index)
        and len(details) == 12
    )
    rows = []
    for key, fit in details.iterrows():
        pop, spec, tag = key
        base = "full" if spec == "V26" else "conservative"
        old = audit["all" if pop == "all" else "exclude_date"]["scores"][
            base + "_R" + tag
        ]
        assert fit.hits == old["hits"] == prior.at[key, "hits"]
        assert (
            fit.seats
            == old["seats"]
            == prior.at[key, "seats"]
            == lists.at[key, "seats"]
        )
        assert max(abs(fit.auc - v) for v in (old["auc"], prior.at[key, "auc"])) < 1e-12
        assert (fit.tie_size > fit.tie_seats) == old["tied_at_cut"]
        rows.append(
            [
                LABELS[pop],
                spec,
                tag,
                f"{old['auc']:.6f}",
                f"{fit.auc:.6f}",
                f"{estimates.at[key, 'auc']:.6f}",
                old["hits"],
                int(fit.hits),
                int(fit.key_hits),
                lists.at[key, "hits"],
            ]
        )
    emit("recreated", rows)


def endpoint(pair, level, tag):
    ref = pair.loc[level]
    change = f"free_{tag}_changes"
    low = int(ref[change])
    high = min(int(pair.at[5, change]), int(ref.k - ref.offers))
    assert 0 <= low <= high <= ref.k - ref.offers
    return low, high


def summaries():
    grid = (
        pd.read_csv(ROOT / "validation/observed/grid.csv")
        .query("not omit_coverage")
        .set_index(KEY)
    )
    old = pd.read_csv(FOLDER / "grid.csv").set_index(KEY)
    select = grid.index.get_level_values("spec").str.startswith("V") & (
        grid.index.get_level_values("cv") == "G"
    )
    assert grid.index.is_unique and old.index.is_unique and len(old) == 156
    assert set(grid.index[select]) == set(old.index)
    grid = grid.loc[:, old.columns]
    replaced = grid.copy()
    replaced.loc[old.index, old.columns] = old
    rows, examples, counts, totals = [], [], [], []
    for label, data in (
        ("Primary", grid),
        ("Historical", replaced),
        ("Omitted", grid[~select]),
    ):
        fixed = data.xs((10, 5), level=("q", "f"))
        gains, changes = [], []
        for tag in ("LW", "W"):
            for item, delta in (("gain", gains), ("changes", changes)):
                v = fixed[f"equal_{tag}_{item}"] - fixed[f"free_{tag}_{item}"]
                assert v.notna().all()
                delta.extend(v)
        g, c = np.array(gains), np.array(changes)
        assert np.all((g == 0) | (c != 0))
        count = {
            (f, s): 0 for f in (6, 7, 8) for s in (range(5, 36, 5) if f == 7 else [20])
        }
        for k, group in data.xs(10, level="q").groupby(level=["pop", "spec", "cv"]):
            pair = group.droplevel(["pop", "spec", "cv"])
            for f, share in count:
                target = (int(pair.at[f, "k"]) * share + 50) // 100
                for tag in ("LW", "W"):
                    low, high = endpoint(pair, f, tag)
                    flip = low < target < high
                    count[f, share] += int(flip)
                    totals.append(
                        [label, *k, tag, f, share, low, target, high, int(flip)]
                    )
                    if k == ("refit", "V26", "G") and tag == "W" and share == 20:
                        examples.append(
                            [
                                label,
                                f,
                                int(pair.at[f, "offers"]),
                                low,
                                high,
                                target,
                                f"{target - low:+d}",
                                f"{target - high:+d}" if target != high else "0",
                                "Yes" if flip else "No",
                            ]
                        )
        both = (fixed.free_LW_minus_W > 0) & (fixed.free_changes_LW_minus_W < 0)
        joint = 100 * fixed.free_joint / fixed.offers
        rows.append(
            [
                label,
                len(fixed),
                int(both.sum()),
                int((joint > 0).sum()),
                f"{joint.median():.2f}",
                int((c != 0).sum()),
                int((g > 0).sum()),
                int((g < 0).sum()),
                int(((c != 0) & (g == 0)).sum()),
                count[6, 20],
                count[7, 20],
                count[8, 20],
            ]
        )
        counts.append([label, len(c), *[count[7, s] for s in range(5, 36, 5)]])
    emit("rankingsensitivity", rows)
    emit("historicalshares", counts)
    emit("registerexample", examples)
    pd.DataFrame(
        totals,
        columns=[
            "scenario",
            "pop",
            "spec",
            "cv",
            "source",
            "f",
            "share",
            "priority",
            "target",
            "alternative",
            "reversal",
        ],
    ).to_csv(OUTPUT / "register_sensitivity.csv", index=False)


model_table()
summaries()
