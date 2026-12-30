# Verifying Quota Decisions in Ranked Appointment Simulations with Protected Bookings

The scripts reproduce all eight tables, six figures and the supporting information for this study. The [study repository](https://github.com/hiiiy-pm/appointment-quota-verification) also provides the four original data archives and the reference results.

## Reproduction workflows

Start in `Research_Code`. The scripts generate figures and the supplementary document locally. No PDF is needed as an input.

| Aim | Command from the directory containing `run_study.py` | Inputs |
| --- | --- | --- |
| Reconstruct the reported results and check the propositions on finite instances | `python -B run_study.py` | Supplied aggregate inputs, timing observations and synthetic designs |
| Refit from four local archives | `python -B run_study.py --raw --input-dir ../Inputs --out ../../Study_Raw` | Original UPV and OULAD archives in an `Inputs/` directory beside `Research_Code/` |
| Refit from the data providers | `python -B run_study.py --raw --download --out ../../Study_Raw` | Public UPV and OULAD archives downloaded by the script |
| Check the stopping rule alone | `python -B Analysis/allocation/verify_stopping.py` | Python standard library and the adjacent `stopping.py` |

Choose one of the two refitting commands. Both verify the archives before fitting. Use a new output directory for each full run. The stopping test writes `output/stopping.csv` in the current working directory.

## Reproduce the paper

Use a clean Python 3.13 environment with assertions enabled. The study used Python 3.13.5. Install pdfLaTeX with the packages listed in `Analysis/Supporting_Information.tex` and make `pdflatex` available on the command line. From this directory run

```sh
python -m pip install -r Analysis/requirements.txt
python -B run_study.py
```

The full run writes to a new `Study_Run` directory beside the submission folder, or beside `Research_Code` if distributed on its own. Choose another new directory with `--out`. Paths supplied to `--out` are relative to the code directory and must be outside the distribution. For example, `--out ../../Study_Repeat` works in the submission layout. The program leaves the original inputs intact.

| Within the new run directory | Contents |
| --- | --- |
| `Supporting_Information.pdf` | Complete supplement with the lettered sections A–M |
| `Analysis/output/article/` | Final `Table_1.csv` through `Table_8.csv` and `Figure_1.pdf` through `Figure_6.pdf` |
| `Analysis/output/tables/` and `Analysis/output/rows/` | Supplementary tables and typesetting inputs |
| `Analysis/output/` | Numerical checks, paired comparisons and plot data |
| `Analysis/output/models/` and `Analysis/output/historical/` | Newly fitted model summaries in the raw run |
| `Benchmark/` | New machine-specific measurements if requested |

The numbered CSVs in `output/article` give the article tables before display rounding. To typeset the manuscript, place `Manuscript.tex` with the six generated figures and run `pdflatex -no-shell-escape Manuscript.tex` twice. Internal labels in `output/components` and `output/figures` belong to individual experiments. In particular, `Figure_S.pdf` supplies supplementary Figure C.1.

### Results to check

| Result | File under `Analysis/output/` | Expected value |
| --- | --- | --- |
| Stopping decisions | `stopping.csv` | Across 442,980 combinations of states and departure caps, 1,650,192 quota decisions include 141,680 determined by the tie order alone. |
| Matched simulations | `frontier/checks.csv` | 35,200 paired scenarios from 1,600 masks and 22 quota settings per mask |
| Checks over the seven local offsets | `order_totals.csv` | Sum the two Main rows. Priority requires 48,758 checks and Initial requires 42,939 across 5,600 decisions, a reduction of 11.9%. |
| Case overlap in Table 8 | `frontier/case_overlap.csv` | For W, the allocations each contain 1,351 cases. They share 1,332 cases and replace 19. |

Two short, independent checks can be run without installing the full numerical environment.

```sh
python -B Analysis/verify_allocations.py
python -B Analysis/allocation/verify_weights.py
```

The first checks feasible subsets, the six-seat example and expected visits. The second enumerates the conditional distance distribution. Neither command requires the student data.

## Refit from the public data

Both data providers distribute the original inputs under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). The simulation design, code and reported comparisons are the work of the study authors. Cite the original datasets separately.

- Igualde-Sáez, A., Maheut, J., Garcia-Sabater, J. P., Marin-Garcia, J. A., Turro, C., Despujol Zabala, I., Puche Garcia, S., Alonso, M., Benlloch-Dualde, J. V., & Soriano Jiménez, P. P. (2025). [StudentDropoutDataset, v1](https://doi.org/10.5281/zenodo.17239943). Universitat Politècnica de València, Zenodo.
- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2015). [Open University Learning Analytics dataset](https://doi.org/10.24432/C5KK69). The Open University, UCI Machine Learning Repository.

| Local filename | Source | Use |
| --- | --- | --- |
| `dataset_2018_hash.zip` | [UPV on Zenodo](https://zenodo.org/records/17239943) | Historical feature preparation |
| `dataset_2021_hash.zip` | [UPV on Zenodo](https://zenodo.org/records/17239943) | Spanish cohort and rankings |
| `dataset_2022_hash.zip` | [UPV on Zenodo](https://zenodo.org/records/17239943) | Subsequent enrolment and one-year outcome |
| `OULAD.zip` | [The Open University on UCI](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) | UK registration, activity and withdrawal histories |

The UCI filename is shortened to `OULAD.zip`. The analysis uses the original contents of all four archives. The `DATA` mapping in `run_study.py` lists the download URLs and identifies the expected archive versions. Retain source attribution and licence notices when sharing these archives and indicate any changes.

To retrieve and verify the original archives and refit all model families, run

```sh
python -B run_study.py --raw --download --out ../../Study_Raw
```

For an existing local copy, use `--raw --input-dir PATH` with the directory containing all four archives. With `Inputs/` alongside `Research_Code/`, use `--input-dir ../Inputs`. Single-process fitting is the default. Increase `--jobs` only if memory permits.

The raw workflow checks the ten model families against their aggregate reference tables and rebuilds the cohort, booking, withdrawal, lottery and verification analyses. `fit_study.py` records per-task logs under `Analysis/output/logs`. Keep the raw working directory private. It contains original records, cached predictions and fitted objects. The `Research_Code` directory contains no student-level records or individual predictions.

## Locate an experiment

Paths below refer to the distributed `Analysis/` directory. The driver places the scripts in `allocation`, `cohorts`, `benchmarks` and `reporting` together at the root of the **working** Analysis directory for their local imports. It creates the shared inputs listed in `shared_inputs.json` there. Run individual component scripts that require other analysis outputs from that working directory after a complete run.

| Paper or supplement | Source and data |
| --- | --- |
| Figure 1, Sections 3–4 and A | `allocation/` contains the threshold, distance, path, stopping and certificate algorithms. `secondary/information.py` generates `secondary/six_places.csv` for all booking pairs and feasible targets. |
| Figure 2, Table 1 and B | `benchmarks/` runs and compares timing experiments. `performance/` holds measured observations. `reporting/` generates the tables and figures. |
| C–G, L and Table 8 | `models/`, `aggregate/` and `results/` contain fitting code, aggregation and reference estimates. `crosscheck/`, `extension/`, `historical/`, `replay/`, `stress/`, `study_mode/` and `validation/` support independent samples and robustness checks. |
| Tables 2–5, Figure 3 and H–J | `cohorts/` reconstructs ranks, allocations, transfers and calendars. `evidence/` and `field/` contain aggregate inputs. `temporal/` and `lottery/` document the two-date and draw protocols. `operations/` models replacement offers and attendance. |
| Figures 4–5, Table 6 and K | `joint/` holds exit, tie, risk and controlled masking inputs. `cohorts/verification_replay.py` and `reporting/verification_report.py` reconstruct the comparisons. |
| Figure 6, Table 7 and M | `frontier/` holds paired check counts and exit caps. `cohorts/adaptive_replay.py` refits the ranking for this design. `reporting/frontier_report.py` produces the paired tables and figure. |

### Interpreting the results

- The six-seat ranking is ABCXYZDEF, with newcomers X, Y and Z. The generated CSV records each booking pair, exact target, ranked count, change in count and the identities gained and lost. The separate exhaustive test covers six candidates in four possible states, six capacities, seven targets and three quota rules.
- `field/Design.md`, `temporal/Protocol.md` and `lottery/Protocol.md` specify different experiments. `workflow.csv` documents the appointment practices cited in the supplement. Appointment lists and commitments are simulated. The source records describe university cohorts.
- In `frontier/checks.csv`, each of four sets has 400 masks, drawn from two intakes and four frames. Each mask hides 40 statuses and appears at seven local offsets, twelve feasible fixed shares of capacity and three no-departure settings. The 35,200 paired rows include the original 12,800 local and one-fifth comparisons. The same numerical quota may appear under more than one design label. Main uses seed offsets 0 and 500000. Repeat uses 1000000 and 1500000 on the same students. The centre assumes every hidden candidate remains eligible and keeps observed departures outside the mask.
- `allocation/stopping.py` computes the intersection and union of feasible quota intervals and tests whether the sign still depends on a status. Supply an ordered sequence of (tier, role) pairs after deleting confirmed exits. Roles H, O and N are booked originals, other originals and newcomers. `allocation/verify_stopping.py` enumerates admissible exits and common orders and checks all four decisions. `allocation/certificate.py` computes the offline minimum for fixed orders.
- `cohorts/adaptive_replay.py` generates `frontier/checks.csv` from the official OULAD archive. The columns `original` and `newcomer` use fixed group preferences. `initial` chooses a group once and `adaptive` revisits the choice. All use the same replies. `common_low` and `common_high` bound the commonly feasible targets. `entry_low` and `entry_high` bound entry. `oracle` uses the realised replies.
- `output/order_totals.csv` and `output/order_by_offset.csv` compare the seven query orders. `output/choice_by_frame.csv` separates screening, ranking, first choice and updates. `output/paired_intervals.csv` uses 20,000 stratified bootstrap draws of whole masks with seed 20261228. PI, IA, IO, IN and PA are first minus second, with P = Priority, I = Initial, A = Adaptive, O = Original and N = Newcomer. Positive differences favour the second method. `output/quota_sensitivity.csv` reports fixed targets and the reasons for checking. These outputs supply Table 7, Figure 6 and Sections M.4–M.7.
- `cohorts/case_overlap.py` refits the full T10/S rankings from the two annual UPV inputs. `frontier/case_overlap.csv` gives the aggregate intersections and differences between the protected ranked and quota allocations in Table 8 and Table M.14.
- The driver verifies the reference inputs and checks seven derived tables after normalising line endings. Three further reference tables are retained because separate comparisons use the original counts. The driver also checks the independently estimated inputs in the raw run.

### Timing experiments

The paper reports recorded observations. Each CSV in `performance/measurements/` holds one measurement type. The first field, `source_series`, identifies the run or block. Remaining fields preserve the original order and precision. The driver separates the series in the working copy. `performance/environments.json` records the software and machine descriptions by original run. The labels match the article. W1–W4 are the Windows series. R1, R2 and R3 correspond to replication, followup and repeat. Suffixes B1–B3 and S1–S3 identify balanced and single blocks. C31–C33 identify the three interleaved trial C blocks. Trial C retains its randomised order, time budgets and solver observations under `performance/interleaved/`.

To measure a new host, add `--fresh-timings` to either full command and use a new output path. This runs additional solver and workload trials. The results in `Benchmark/` depend on the host and do not replace the article measurements. A zero solver budget denotes an unrestricted run. Timings distinguish setup, solving, path return and replay. A returned optimal path can precede the solver's proof of optimality. Include only jointly certified instances when reproducing the matched timing comparison.

## Sharing and data access

Keep the source archives separate from the analysis files. Exclude working directories with linked records, fitted models or individual predictions from shared materials. Cite the original data providers using the two dataset DOIs above. The supplied tables report aggregates or simulated designs. File attributes preserve the byte representation of checksum-verified inputs across Git clients.

## Supplementary table key

The following internal CSV identifiers locate the corresponding numbered tables in `Analysis/output/tables`.

| CSV key | Table | CSV key | Table | CSV key | Table |
| --- | --- | --- | --- | --- | --- |
| A1 | C.1 | K2 | D.10 | P7 | E.7 |
| A2 | C.2 | K3 | D.11 | Q1 | E.8 |
| B1 | C.3 | L1 | D.13 | Q2 | E.9 |
| C1 | C.4 | M1 | D.14 | R1 | F.10 |
| C2 | C.5 | M2 | D.15 | R2 | F.11 |
| C3 | C.6 | M3 | D.16 | S1 | E.10 |
| C4 | C.7 | N1 | F.1 | S2 | E.11 |
| E1 | C.8 | N2 | F.2 | S3 | E.12 |
| F1 | C.9 | O1 | F.3 | S4 | E.13 |
| G1 | C.10 | O2 | F.4 | S5 | E.14 |
| G2 | C.11 | O3 | F.5 | T1 | E.15 |
| G3 | C.12 | O4 | F.6 | T2 | E.16 |
| H1 | D.1 | O5 | F.7 | T3 | E.17 |
| I1 | D.2 | O6 | F.8 | U1 | E.18 |
| I2 | D.3 | O7 | F.9 | V1 | E.19 |
| I3 | D.4 | P1 | E.1 | V2 | E.20 |
| J1 | D.5 | P2 | E.2 | W1 | E.21 |
| J2 | D.6 | P3 | E.3 | W2 | E.22 |
| J3 | D.7 | P4 | E.4 | W3 | E.23 |
| J4 | D.8 | P5 | E.5 | X1 | E.24 |
| K1 | D.9 | P6 | E.6 |  |  |
