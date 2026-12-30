# Verifying Quota Decisions in Ranked Appointment Simulations with Protected Bookings

Which applicants lose a place when a service honours existing bookings? In the October simulation, a quota of 137 appeared to admit 16 additional newcomers. Reconstructing the displaced applicants showed that ranked filling admitted 140 newcomers, so the quota reduced entry by three.

This repository contains the Python code, original datasets and numerical results for the study. The simulations use records from two universities to construct ranked lists. The booking registers, quotas and eligibility checks are experimental scenarios.

[Article tables](Results/article/) · [Results index](Results/index.csv) · [Data sources](Inputs/README.md) · [Methods and file guide](Research_Code/README.md)

## Reproduce the study

Use **Python 3.13** with assertions enabled. The reference environment used Python 3.13.5. Full runs also require **pdfLaTeX** on the system path, with the packages listed in the [supplement source](Research_Code/Analysis/Supporting_Information.tex). The program builds the figures and supplement locally.

Clone the repository and run the following commands in a clean Python environment.

```sh
git clone https://github.com/hiiiy-pm/appointment-quota-verification.git
cd appointment-quota-verification/Research_Code
python -m pip install -r Analysis/requirements.txt
```

### Rebuild from the supplied summaries

```sh
python -B run_study.py --out ../../Study_Run
```

This workflow uses the aggregate estimates, recorded timing observations and simulation designs supplied in [Research_Code](Research_Code/). It reconstructs the comparisons, tests the allocation algorithms and produces eight article tables, six figures and the supporting information.

### Refit from the original data

```sh
python -B run_study.py --raw --input-dir ../Inputs --out ../../Study_Raw
```

This workflow verifies all four archives, fits the ten model families and reconstructs the cohort and allocation experiments. It checks the new estimates against the supplied summaries. To fetch the same archives from the original providers, replace `--input-dir ../Inputs` with `--download`. The default is one fitting process. Use `--jobs` with a positive integer for parallel fitting on a machine with sufficient memory.

Both commands write to a new directory **beside the repository**. Choose a new output path for each run. The program resolves `--out` relative to `Research_Code/`. Keep raw work directories private because they contain linked records and individual predictions.

| Within a run | Contents |
| --- | --- |
| `Analysis/output/article/` | Tables 1–8 as CSV files and Figures 1–6 as vector graphics |
| `Analysis/output/` | Simulation outcomes, paired estimates and checks of the theoretical results |
| `Supporting_Information.pdf` | Supplementary sections A–M, typeset from the source and computed results |

For a short test of the stopping rule, run `python -B Analysis/allocation/verify_stopping.py` from `Research_Code/`. This uses only the Python standard library and the adjacent stopping module. It writes `output/stopping.csv` in the current directory.

## Check the main findings

| Question | Result | Evidence |
| --- | --- | --- |
| Does the quota expand entry? | With 490 bookings protected in October, ranked filling admitted 140 newcomers and the quota admitted 137. | [Table 2](Results/article/Table_2.csv) |
| When can eligibility checks stop? | In 1,650,192 quota tests, 141,680 decisions depended only on the tie draw. | [Stopping decisions](Results/analysis/stopping.csv) |
| How much does the first group choice save? | Across seven local offsets and 5,600 main-sample decisions, Initial required 42,939 checks and Priority required 48,758, a reduction of 11.9%. | [Table 7](Results/article/Table_7.csv) · [Totals](Results/analysis/order_totals.csv) · [Paired intervals](Results/analysis/paired_intervals.csv) |
| Does an unchanged case count imply the same people? | Under W, both allocations included 1,351 cases. They shared 1,332, with 19 cases unique to each allocation. | [Table 8](Results/article/Table_8.csv) · [Case overlap](Research_Code/Analysis/frontier/case_overlap.csv) |

The [results guide](Results/README.md) maps article and supplementary tables to the underlying files and explains how to compare a new run with the reference outputs. The timing tables use recorded measurements. The optional `--fresh-timings` flag benchmarks a new machine separately.

## Data and attribution

We thank the teams at the Universitat Politècnica de València and The Open University for making their datasets publicly available.

- Igualde-Sáez et al. (2025). [StudentDropoutDataset, v1](https://doi.org/10.5281/zenodo.17239943). Universitat Politècnica de València, Zenodo. The three annual archives cover historical features, the Spanish cohort and subsequent enrolment.
- Kuzilek, Hlosta and Zdrahal (2015). [Open University Learning Analytics dataset](https://doi.org/10.24432/C5KK69). The Open University, UCI Machine Learning Repository. The UK experiments use registration, activity and withdrawal histories.

Both datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve the source attribution and licence notices and identify any changes. The [data guide](Inputs/README.md) provides full citations and archive names. The dataset licences apply to the original data.
