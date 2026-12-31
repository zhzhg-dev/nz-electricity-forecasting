# V7 | Offline comparison contract

This protocol fixes controls for an **exploratory replication**. The 2026 panel and
initial blend and rolling calibration results were already examined. This is not a
registered or blind test. Dates below are Pacific/Auckland; all horizons use elapsed
UTC half-hours. No trial, product, release, bidding or price data are involved.

* Forecast the UNI 30-minute average starting six hours after a nominal issue.
  Compare the same target and mask within an experiment. Report by target time.
  Do not pool different masks or count half-hours as independent runs.
* Short: 5 unavailable periods. Compare the fixed equal share of the archived
  three-seed N-HiTS point and weather expert median against each component.
  Dry blend and slower weather are controls. One secondary expanding, shrunk
  adaptive weight; no tuning on the evaluation months.
* Long: 24 unavailable periods, with 8, 18 and 36 as stress cases. Keep the
  original frozen long-gap point as reference. Compare matched monthly
  residual fits with/without temperature and with slower weather; +8 and +12
  hours are assumed availability times. Exclude the V5-specific thermal ramp.
  No 2025 median offsets in the baseline for residual training.
* Annual: independently refit a demand-only 12-hour-gap challenger for each
  January–November in 2024, 2025 and 2026. Compare seasonal, ramp and anchor.
  Do not project weather improvements into years without archived forecasts.
* Candidate labels must have ended seven days before a fitting cutoff; cutoff is
  five minutes before the first issue of the update. Compare points by MAE
  and paired target-day differences, seven- and fourteen-day block sensitivity.
  Include 06:00–11:59, June–August and November. High load is defined at
  1,836 MW, only for evaluation, never an input. Report bias as prediction minus actual.
* At the 12-hour gap test a direct residual quantile tree against the weather
  specialist's empirical intervals. Score April–November, using January–March
  for feedback warm-up. Compare unadjusted and pooled trailing 28/90-day
  expansions to a 28-day expansion stratified by **predicted** level. Use a
  fixed threshold of 90% of 1,836 MW and at least 96 settled rows per group;
  otherwise use the pooled radius. No data-dependent selection of thresholds.
  Evaluate 90% coverage, width, interval score, upper/lower misses and actual
  high-load coverage together. Expanding intervals does not change peak probabilities.
* These comparisons are descriptive. Use another unseen winter before selection.
  An exploratory 3% point gain, 88–92% marginal coverage and at least 85% high-load
  coverage are diagnostic targets, not automatic promotion rules.

## Follow-up after seeing monthly scores

April coverage and June peak coverage were weak. As a **post hoc** sensitivity,
also try the larger of the pooled 90-day and grouped 28-day radii at each issue.
Report the cost in width and score, even if coverage improves. Repeat the
direct quantile fit at the later +12 h weather arrival assumption. These
additional checks do not replace the original contrasts or select a new winner.
