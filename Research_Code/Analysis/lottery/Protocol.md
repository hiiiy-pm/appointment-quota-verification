# Earlier-information booking rules | exploratory supplement

This analysis was specified after the two priority calendars and the retrospective upper bounds were known. It was not preregistered. The question is whether a booking law using information recorded through day 20 can give a direction opposite to priority booking. No day-41 ranking is used to assign booking weights. Recorded dates do not establish ingestion times.

## Estimands

Within each season retain the first ceiling(k/2) on the original day-20 list. Choose a subset of the remainder to bring initial bookings to ceiling(3k/4). The reference takes the earliest ranks. Under each alternative the probability of a subset is proportional to the product of its weights. All weights are one for the primary comparison. Secondary comparisons double the weights of students with, then without, any registered activity on days 14-20. These values specify sensitivity scenarios. They do not estimate individual response rates. No students outside the original list can book early.

Revoke a booking on recorded departure. Compare fixing the newcomer count M at one fifth of capacity, rounded to the nearest integer, with filling remaining places by day-41 priority. The primary estimand is the probability of a strict change of sign relative to day-20 priority under uniform sampling, separately in February and October. The primary analysis allows different release counts. A conditional analysis holds the surviving booking count equal to the reference. This conditioning is retrospective. It removes variation in vacancies, and cannot describe a rule executable in advance. A tie is neither direction. The tables include all scenarios.

## Exact calculation

Let X original members exit, and let j denote the jth highest-ranked outsider on day 41. Let Y be the number of surviving unbooked originals ranking below that outsider. All other surviving originals consume places before j, either through bookings or priority. Thus j enters exactly when k - X - Y + j <= k, or Y >= j - X. There are enough outsiders and X <= M <= k minus initial bookings in both seasons.

The complement of a booked subset has mass proportional to the product of 2/w over its unbooked members, since its size is fixed. Split the remaining day-20 pool into surviving originals below j and everyone else. For each part compute coefficients of the product of (1 + 2z/w) over members. Multiply coefficients whose degrees sum to the number unbooked and sum those where the first degree reaches j-X. Divide by the analogous unrestricted sum. For the matched comparison, remove exits from the pool and fix the unbooked survivor count. The omitted exit factor is constant across subsets and cancels. Integer arithmetic precedes the final division.

Write Q(j) for this tail probability. Expansion, tie and restriction have probabilities 1-Q(M), Q(M)-Q(M+1) and Q(M+1). The priority comparison is positive in February and negative in October. Opposite directions therefore use Q(M+1) and 1-Q(M), respectively. These are scenario probabilities conditional on fixed rankings and observed eligibility, without Monte Carlo error or population inference. A positive probability alone does not establish practical importance.

## Bounds from aggregate counts

For uniform sampling let N be the remaining pool and U the unbooked count. If S of the N are surviving originals below j, Y has a hypergeometric distribution with parameters N, S and U. With the first half booked, e entrants imply e-X surviving originals without places. If e >= j all of these rank below j. At the priority 75% register, when entry falls short of j, every unbooked survivor below j is excluded. At most the number of additional surviving bookings can be added to that excluded count to bound S above. Monotonicity in S gives conservative outer bounds.

For February j=71, X=15. Entry of 107 at half implies S >= 92. At priority 75%, entry of 67 and 86 additional surviving bookings imply S <= 52+86=138. In the matched analysis N=169 and U=83. The tail at 56 ranges between 0.0006791465 and 0.9999998512 using these bounds. These limits need not be sharp. They cannot establish that a reversal is typical. The script `bounds.py` computes bounds for all eight tails. `exact.py` checks the uniform probabilities against those bounds.
