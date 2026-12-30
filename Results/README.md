# Numerical results

The [result index](index.csv) maps the 217 CSV outputs shared by both workflows and 62 additional outputs from refitting to their files in the repository. Each row gives the path relative to the run's `Analysis/output/` directory, the repository path, the paper table where applicable and the number of data rows. A single file may serve several computations. Files that also serve as study inputs are stored once under [Research_Code/Analysis](../Research_Code/Analysis/).

## Article tables

| Table | What to compare |
| --- | --- |
| [1](article/Table_1.csv) | Median time for each stage of the initial benchmark, in milliseconds. The joint set contains the 30 systems certified by the integer program in each of the first three series. |
| [2](article/Table_2.csv) | Ranked entry and quota targets at the day-41 update under two booking levels. Read B as February and J as October. |
| [3](article/Table_3.csv) | Probabilities of expansion, equality and restriction under uniform booking draws, in percent. |
| [4](article/Table_4.csv) | Minimum numbers of legal exchanges for local and shared places. An infinite cost denotes an unreachable target. |
| [5](article/Table_5.csv) | Changes in reachability and cost as additional bookings are protected. |
| [6](article/Table_6.csv) | October entry ranges and probability bounds at a quota of 137. Multiply probabilities in the final two columns by 100 for percentages. |
| [7](article/Table_7.csv) | Mean eligibility checks by offset for seven query orders and the offline minimum. The fixed row uses a quota of one fifth of capacity. |
| [8](article/Table_8.csv) | Allocation of 2,027 places with 1,014 protected bookings in the UPV comparison. The [overlap table](../Research_Code/Analysis/frontier/case_overlap.csv) counts cases retained, removed and added. |

## Supplement and experiments

- [Supplementary CSV tables](supplement/) use the section and table numbers from the supplement. The [mapping of internal identifiers](../Research_Code/README.md#supplementary-table-key) translates the 62 corresponding filenames produced by the scripts. Other supplementary tables are constructed from computed rows or from the [supplement source](../Research_Code/Analysis/Supporting_Information.tex).
- [Analysis outputs](analysis/) include [path coverage](analysis/path_coverage.csv), [stopping decisions](analysis/stopping.csv), [query totals](analysis/order_totals.csv) and [quota sensitivity](analysis/quota_sensitivity.csv). Filenames beginning with `Figure_` within `analysis/` are internal experiment identifiers. Use `Analysis/output/article/` in a new run for the six final figures.
- [Model results](../Research_Code/Analysis/results/) contain the reference estimates for the ten model families. [Further refit outputs](refit/) cover the historical models and the four stress-test groups. The index also locates the cohort, lottery, ranking and booking results used in the analyses.

## Paired comparisons

The [query counts](../Research_Code/Analysis/frontier/checks.csv) contain 35,200 paired decisions. Each mask hides 40 eligibility statuses. A mask is reused at 22 quota settings, so the independent resampling unit within each stratum is the mask. The Main and Repeat simulations use different seeds on the same cohorts.

The [interval estimates](analysis/paired_intervals.csv) use 20,000 stratified bootstrap draws. The contrast is the first order's mean cost minus the second's. P denotes Priority, I Initial, A Adaptive, O Original and N Newcomer. For the Main sample, select `Both`, `seven` and `PI` to obtain a mean saving of 1.039 checks per decision with a 95% interval of 0.991 to 1.087. Updating the initial choice saved 99 further checks in Main and added 27 checks in Repeat.

## Compare a run

For a run from the supplied summaries, select the rows marked `both` in the [result index](index.csv). For a run from the original archives, use all 279 rows. Compare each file under `Analysis/output/` with the corresponding repository file. Small floating-point differences can occur across numerical environments.
