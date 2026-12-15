# V4 | Locked comparison plan

Decision: does a delay-aware point and distribution forecast merit **shadow** evaluation?
Primary contrast: median forecast mean absolute error (MAE) minus current policy, 6 h
lead with 150 minutes of unavailable trailing observations. Secondary grid:
all four service horizons and 0–7 unavailable half hours. Compare against the
released blend with complete data and the median of four elapsed-week analogues
otherwise. Also report a simple shifted ramp and delayed tree where available.
A win against a fallback alone is not proof of best-in-class performance.

* Keep the issue, target and truth from both 2026 forward panels, including their
  original end embargoes. Winter is a nested slice by target NZ date. Do not sum
  the scenarios as independent samples. The 2026 series was already inspected
  in earlier studies: this is retrospective, not a new blind test.
* Use the 2023–24 snapshot for base learning; deterministic randomized lags,
  never move the target. Tune on Jan–Jun 2025 only. Use Jul–Nov for stacking
  and event calibration, December for outer interval correction. Both issue
  and target end must fit in the specified period. Freeze before scoring 2026.
* Assess the deployable seven-quantile CatBoost model separately from point
  combinations and experimental sequence models. Do not pick a replacement
  based on 2026. Compare errors in MW, paired seven-day block intervals, risk
  for >=1,836 MW, interval width and coverage, weighted interval score (WIS).
  Assess cold/warm CPU inference separately from I/O.
* Historical gaps are synthetic. No realized weather in the core model. Only
  actual timestamped receipts can support deployment evidence. Do not switch
  the serving pointer on an offline score. Keep failures, pending labels and
  unserved cycles visible.
