from pathlib import Path
from inputs import table_path
from plots import save_figure
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

D = Path(__file__).resolve().parents[1] / "results"
O = D.parent / "output"
for k in ("rows", "figures"):
    (O / k).mkdir(parents=True, exist_ok=True)
b = pd.read_csv(table_path(D / "main/paired.csv")).set_index(["pop", "contrast", "metric"])
c = (
    pd.read_csv(table_path(D / "main/comparisons.csv"))
    .query("seed==0")
    .set_index(["pop", "spec", "cv", "q", "change"])
)
rows = []
labels = []
data = []
ns = []


def signed(v):
    return f"${v:+d}$" if v else "0"


def ci(x, d, m=1):
    return ("${:+." + str(d) + "f}$ [${:." + str(d) + "f}$, ${:." + str(d) + "f}$]").format(
        x.point * m, x.low * m, x.high * m
    )


for pop, label in [("all", "Full"), ("refit", "Retained")]:
    for k in ("V10", "T10", "V26", "T26"):
        for f in "GS":
            j = pop, k, f
            v = c.loc[j + (10, "W-L")]
            u = c.loc[j + (10, "LW-L")]
            a, t = [b.loc[(pop, k + "_" + f + "_W-L", m)] for m in ("auc", "recall10")]
            assert (
                np.isclose(a.point, v.delta_auc)
                and round(t.point * (3003 if pop == "all" else 2306)) == v.net
            )
            rows.append(
                " & ".join(
                    [
                        label,
                        k + "/" + f,
                        ci(a, 4),
                        ci(t, 2, 100),
                        signed(int(v.net)),
                        signed(int(u.net)),
                    ]
                )
                + r" \\"
            )
            z = [c.loc[j + (q, "W-L")] for q in range(5, 31, 5)]
            data.append([int(t.net) for t in z])
            ns.append([t.min_net <= 0 <= t.max_net for t in z])
            labels.append(k + "/" + f)
(O / "rows/grid.tex").write_text("\n".join(rows) + "\n")
x = np.array(data)
assert ((x[:, 0] < 0) & (x[:, 1] > 0)).sum() == 4 and ((x[:, 0] > 0) & (x[:, 1] < 0)).sum() == 3
assert np.sum(ns) == 3 and (np.any(x > 0, axis=1) & np.any(x < 0, axis=1)).sum() == 9
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.12))
cmap = LinearSegmentedColormap.from_list(
    "diff", ["#9f3e13", "#f5d7b9", "#f8f9f9", "#b2e2de", "#086361"]
)
for i, ax in enumerate(axs):
    ax.imshow(x[i * 8 : (i + 1) * 8], cmap=cmap, norm=TwoSlopeNorm(0, -150, 150), aspect="auto")
    ax.set_xticks(range(6), [f"{q}%" for q in range(5, 31, 5)])
    ax.set_yticks(range(8), labels[:8])
    ax.tick_params(length=0)
    ax.set_title(["Full cohort", "Retained cohort"][i], loc="left", weight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for h in range(8):
        for w in range(6):
            y = h + 8 * i
            a = x[y, w]
            ax.text(
                w,
                h,
                f"{a:+d}" + ("†" if ns[y][w] else ""),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if abs(a) > 108 else "#132635",
            )
    for t in [1.5, 3.5, 5.5]:
        ax.axhline(t, lw=2, color="white")
fig.tight_layout()
save_figure(fig, "D1", bbox_inches="tight")
