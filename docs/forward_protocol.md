# Locked comparison: can a neural blend improve the demand replay?

The original full test (2026 January–October) has already been examined. It is a
**retrospective diagnostic** for this upgrade. Before downloading another month,
we fixed the following test for **November 2026** (New Zealand local time).
This is a dated engineering protocol, not a claim of external preregistration.

- **Cases:** use exactly the same issue times for the four-week ramp, v2 quantile
  tree median, a three-seed UNI multi-output neural network, and a convex blend.
  Target is mean MW during the half-hour beginning 30 min, 1 h, 6 h or 24 h
  after issue. Both issue and completed target must be inside the respective
  evaluation window. Never fill a missing target. Log eligible counts.
- **No retuning on the new month.** Fit tree and network parameters on labels
  complete by 1 January 2025. Preserve the original tree band (calibrated in
  2025 H1). Fit one blend weight per horizon by minimizing MAE on July through
  November 2025, in 0.05 increments from zero to one neural weight, preferring
  the smaller neural weight in a tie. Reserve December for initial calibration.
- **Adaptive intervals:** at issue t use errors of targets that **ended** in
  (t − 28 elapsed days, t]. Divide absolute error by half the frozen v2 band
  width (minimum scale 1 MW). Multiply today's scale by rank
  ceil(0.90 × (n + 1)) in that trailing distribution. Compare symmetric bands
  around the unchanged tree and the blend, including width and interval score.
  Require at least 336 completed examples; report failure rather than silently
  dropping origins. Historical labels remain proxies for end-of-period availability.
- **Primary endpoint:** difference in one-hour MAE (blend minus v2, negative
  favours blend). Secondary endpoints: other leads, MAE versus ramp, interval
  score, coverage, width, observed high-load coverage and monthly diagnostics.
  Show all comparisons, not just the winning model or horizon. Do not claim an
  across-season win from one month or treat the new replay as a live service.
- **Uncertainty:** sample paired differences by NZ calendar day in circular
  seven-day blocks, 2,000 resamples, seed 20261214. Keep original slot weighting
  within each sampled day. Report percentile 2.5% and 97.5% bounds; only about
  four nonoverlapping weeks exist in November. These are descriptive uncertainty
  bands, not an independence test, simultaneous inference, or a coverage guarantee.
- **Display:** keep v2 accessible regardless of the outcome. No replacement of
  historical artifacts or quiet deployment of a hand-picked winner.
