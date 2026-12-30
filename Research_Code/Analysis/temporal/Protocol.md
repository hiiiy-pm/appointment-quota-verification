# Two decisions in a closed advising cohort

This retrospective analysis asks whether changing who holds a fixed number of surviving bookings can reverse the sign of the allocation contrast. We specified the comparison after earlier OULAD analyses and before refitting the models. The analysis was not preregistered.

## Calendar and information

For February and October starts separately, train on the 2013 presentation and apply to the corresponding 2014 presentation. By design, even the last day of the 2013 start month plus 120 days precedes the first day of the same month in 2014. This separates training outcome windows from test entry at day 20. Historical data availability and posting delays remain unobserved. Exclude every student on the corresponding 2013 registration file from testing in that season. The two analyses may overlap.

Use students with a known registration date by day 20 and no recorded unregistration through that day. Allow modules represented in the day-20 training cohort. Keep the alphabetically first eligible module for each student. At day 41 retain only those still registered on that same module. No late entrants or module changes. Missing unregistration means no recorded event. This assumes adequate recording through day 120 and does not establish continuous attendance.

At each landmark fit a separate training-only standardisation and logistic regression (C = 1). Inputs are module indicators, registration day, total clicks, active days, last seven days of clicks and days since the last click (cutoff plus one for none). Count only positive daily totals from registration or day zero, whichever is later, through the landmark. Exclude final result, marks, annual covariates and future activity. Predict dated unregistration on days 21–120 and 42–120 respectively. Break ties by a fixed random permutation on sorted student keys. Record ties at the capacity boundary. No calibration or causal interpretation is intended.

## Decision and falsification

Day 20 fixes capacity k at the ceiling of 10% of the initial cohort and fixes the target M at 20% of k rounded to the nearest integer. This approximates the illustrative Spanish ratio and differs from the historical two-model minimum. Reserve the first ceiling(pk) original members for p in 0, .25, .50, .75, 1. On day 41 release exited students and protect surviving reservations. Exact M is feasible if max(0,k−A) ≤ M ≤ min(B,k−F) where A and B count surviving originals and other eligible students and F counts protected places. Otherwise report the reason and leave the fixed comparison missing. The cohort must have at least k survivors.

The primary comparison continues from the same surviving half-capacity register to the surviving three-quarter count. Take day-41 score order after protection. In the alternative continuation confirm still-unbooked original members of that allocation first. At matched F compare the signed difference M minus flexible entrants in each sequence. A strict sign difference establishes that identities can reverse the comparison in this instance. Same signs are inconclusive about other sequences. Ties and infeasibility are separate outcomes. Repeat at full booking as a boundary check. These are constructed histories with no claim about actual replies.

Report day-41 to day-120 recorded events in each protected list, membership turnover, departures, omissions of names from the unprotected ranking, prediction discrimination and cutoff ties by season. The missing names are hypothetical omissions. No observed cancellations or appointment attendance enter the analysis. Booking levels are dependent scenarios. We report all outcomes, including null results, without significance tests.

Source: Kuzilek, Hlosta & Zdrahal (2015), Open University Learning Analytics Dataset, https://doi.org/10.24432/C5KK69.
