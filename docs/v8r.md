# Predicting a high half-hour is not the same as catching its start

**Decision: keep the reference alert rule for this study.** A dedicated
load classifier missed more starts and generated more false alarms than a
weather-adjusted load forecast with historical residuals. Weather improved
the classifier substantially, but its small probability advantage over the
reference was uncertain. No alert, service, or dashboard policy was changed.

This is the high-load component of the [V8 plan](v8/experiments.json).
It is a retrospective Upper North Island replay: hide the latest 12 hours
of load and predict the half-hour **starting six hours after issue**.
A high slot means at least **1,836 MW**, a project label, not a grid safety limit.

## What a 20% alert would have done

Over January–November 2025 and 2026, 32,040 scheduled predictions yielded
32,026 labelled slots, including 1,604 high slots and **278 distinct starts**.
The alarm threshold was fixed before evaluation. Brier score is the mean
squared error of probabilities against the binary outcome; lower is better.

| Strategy | Brier ↓ | Starts covered | Exact new alarms | Within 60 min | False slots | Missed high slots | FP + 4FN ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 · weather ridge + residuals | 0.01457 | 231 | 116 | 228 | 730 | 166 | 1,394 |
| R1 · load classifier | 0.01730 | 213 | 104 | 209 | 785 | 221 | 1,669 |
| R2dry · second-stage logit only | 0.01735 | 217 | 104 | 211 | 831 | 212 | 1,679 |
| R2 · logit + temperature | 0.01436 | 224 | 104 | 221 | 728 | 158 | 1,360 |

These counts answer different questions:

* **Covered:** the alarm is active for the first high slot after an observed
  low slot. An ongoing alert qualifies. If the previous actual is unknown,
  no start is declared; the current known slot still contributes to Brier.
* **Exact:** the alarm switches from off to on for the start itself.
  The previous alarm must be known. Each Jan–Nov forecast window starts
  without a prior alarm; no actual start fell at either window boundary.
* **Within 60 minutes:** in time order, match each start to its closest
  unused new alarm targeting that slot or either preceding half-hour.
  Freeze matches before splitting into months. An alert can have expired by
  the start, so this count need not be a subset of covered starts. Of the
  228 R0 matches, 116 target the start, 95 target 30 minutes before and 17
  target 60 minutes before. Actual issue lead is 6, 6.5 or 7 hours respectively.
  A fixed +6 h forecast alone does not establish earlier warning.
* **False and missed** are per half-hour, not counts of alert episodes. The
  4:1 loss is a fixed scenario, not financial savings. Lowering R0 from 20%
  to 10% covered 17 extra starts but generated 497 additional false slots.
  The weighted loss increased from 1,394 to 1,539. At 50% it was 1,928.

[Thresholds and seasonal breakdown](../reports/v8r/warnings.csv) ·
[Paired event changes](../reports/v8r/events.csv) ·
[Reliability bins](../reports/v8r/reliability.csv).

## Which conclusions are supported?

**Planned H4 comparison, R1 vs R0:** Brier worsened by 18.75%. The paired
difference was +0.00273 (7-day 95% range +0.00161 to +0.00410).
R1 caught 9 starts that R0 missed but lost 27, a net decline of 6.47
percentage points. Its false alarms increased from 109.28 to 117.51 slots
per 100 observed NZ dates. The required 3% Brier improvement, non-increasing
cost, non-decreasing start coverage and 5% cap on extra false alarms were
all missed. These are different end-to-end strategies, not a pure comparison
of classifier versus regressor. [Decision](../reports/v8r/decision.csv).

**Matched weather diagnostic, R2 vs R2dry:** adding temperature to the same
second-stage logistic calibration cut Brier by 17.27% (difference −0.00300,
range −0.00458 to −0.00170). The net gain of seven covered starts has a
range spanning zero. The point estimate is not evidence of a reliable
improvement in event timing.

**Exploratory comparison, R2 vs R0:** R2 reduced weighted slot loss by 34
but covered seven fewer starts (nine gained, sixteen lost). Its Brier
difference of −0.00021 spans zero at both block lengths. R2 was better on
Brier in 2025 but slightly worse in 2026. Do not switch policies from these
aggregate rankings. [Paired estimates](../reports/v8r/contrasts.csv) ·
[Probability scores](../reports/v8r/probabilities.csv).

## Controls and timing

| Matched point predictor | MAE (MW) | RMSE (MW) |
|---|---:|---:|
| Additive model, calendar and temperature splines | 54.16 | 71.19 |
| D10, annual demand tree | 41.19 | 57.15 |
| D10 with weather ridge correction | 39.36 | 52.77 |
| Q101 weather quantile median | 36.90 | 50.57 |

These are different tasks. [Point accuracy](../reports/v8r/points.csv)
uses 30,585 labelled, directly fitted rows, not all 32,026 risk rows. Q101
is refit for 22 months and reconciled with the [weather study](v8q.md).
The additive model uses periodic clock and annual splines (12 and 8 knots),
two temperature splines (6 knots), weekday, holiday, last visible load and
weekly median, with standardized ridge penalty 1.

1. **R0.** Correct the annual D10 estimate with standardized ridge
   (penalty 1,200, correction limited to ±150 MW). Among the last 365 days
   of mature out-of-time weather forecasts, use the 384 nearest in forecast
   level. Add their errors to the new point and count threshold exceedances.
   With no weather use dry analogs. For insufficient history or missing direct
   inputs use recent prevalence. Empirical estimates use (hits + 0.5)/(n + 1).
2. **R1.** Train a separate CatBoost classifier on 57 demand/calendar
   features starting in 2023 (Logloss, depth 5, 200 trees, rate 0.05,
   seed 8103). Apply Platt calibration only to historical out-of-time logits.
   Clip probabilities to [0.0001, 0.9999] before computing logits. If the
   classifier is unavailable use dry empirical risk. Without sufficient
   calibration data retain the raw probability.
3. **R2dry and R2.** Fit L2 logistic regressions (C=1) to the historically
   issued R1 logits, with or without eight standardized forecast weather
   features. The two fits have identical rows. When missing inputs or class
   support prevent this comparison both return R1.

All monthly training pools require target end + 168 hours ≤ NZ month start
minus five minutes. Fit each classifier or calibration layer only with at
least 100 positive and 100 negative slots and 20 distinct positive target
dates. R1's calibration and the R2 pair start from historical predictions
in 2024. Of 32,040 evaluated issues, 30,586 have full model inputs and
1,454 take the same empirical fallback. We exclude 14 missing actuals only
from scoring. The alert sequence remains intact across missing truth.
[Coverage](../reports/v8r/coverage.csv) · [Point fitting history](../reports/v8r/point_folds.csv)
· [Classification and calibration history](../reports/v8r/risk_folds.csv).

False slots per 100 days use distinct observed NZ target dates (668,
including partial dates). PR-AUC uses trapezoidal integration and is
reported separately from average precision. Months without a high slot
have no recall or PR-AUC. All comparisons use paired losses or paired
start outcomes, in 5,000 moving-block resamples of 7 or 14 consecutive NZ
target days within year (seed 80128). For events we resample counts by
start date, retaining zero-event dates and omitting draws without starts.

This is not an unseen trial. The data include historical weather hindcasts
and the assumed 8-hour weather delay is not a receipt timestamp. See
[the provenance and limitations](v8q.md#weather-provenance-and-limits).
Uncertainty ranges describe these years, conditional on fitted models.
The next experiment should evaluate an explicit onset predictor, with the
same alert budget and a fresh test window, before reconsidering alert policy.

## Reproduce

With Python 3.12 and the repository snapshots:

```sh
python -m pip install -r requirements-v4.txt
python -m pytest -q tests/test_v8_rstudy.py tests/test_v8_revents.py tests/test_v8_rclass.py tests/test_v8_rpoint.py tests/test_v8_rledger.py
python -m src.v8.rstudy --verify reports/v8r
```

The last command runs offline. For a private audit use a fresh directory:
`python -m src.v8.rstudy --output ../risk-audit --ledger`, followed by
`python -m src.v8.rstudy --verify ../risk-audit --ledger`.
The [manifest](../reports/v8r/manifest.json) records input hashes, model
settings and versions. Per-issue and per-event rows are not published.

Methods note: [Kassis, Agarwal, He, Patel & Brueckner (2026), Scientific Agent Skills:
A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065)
(v2) informed the design and evidence review checklists, not the measured results.
