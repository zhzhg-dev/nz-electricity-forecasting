# Can forecast temperature reduce errors when UNI readings are late?

**Yes in this replay; not yet a release decision.** At a six-hour nominal
lead with five unavailable half-hours, adding thermal features to the same
specialist reduced mean absolute error (MAE) by **2.66 MW** across January
to November 2026 and **5.81 MW** in winter. Paired seven-day block ranges
for weather minus no weather were [−4.07, −1.45] and [−9.69, −2.34] MW.
The weather model still underestimated actual high loads by **42.42 MW**
on average, worse than the frozen V4 candidate's 37.76 MW shortfall.

[Scores](../reports/v5_weather.csv) · [Case ledger](../reports/v5_weather_predictions.csv.gz) ·
[Monthly fits](../reports/v5_weather_folds.csv) · [Inputs and versions](../reports/v5_weather_run.json)

## Same targets, different information

January–November 2026: 16,008 matched half-hours per model, 838 at or above
1,836 MW. MAE, weighted interval score (WIS) and width are MW; lower MAE,
WIS and Brier scores are better. Coverage is for the nominal 90% interval.
High coverage conditions on **observed** high load for evaluation only.

| Forecast | MAE | WIS | Width | Coverage | High coverage | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Frozen V4 candidate | 42.67 | 25.69 | 183.36 | 90.11% | 77.80% | 0.01608 |
| Specialist without weather | 41.46 | 24.58 | 177.05 | 89.46% | 85.80% | 0.01492 |
| Weather, +8 h | 38.80 | 23.06 | 175.66 | 90.88% | 89.50% | 0.01344 |
| Weather, +12 h | 39.00 | 23.23 | 176.09 | 90.84% | 89.38% | 0.01356 |

Only the contrast with the **specialist without weather** isolates the thermal
feature set. V4 has a different fit window, training objective and calibration,
and is a historical shadow benchmark, not a current market forecast. The
[three-seed N-HiTS reference](../reports/v4_matched.csv) still beats the
weather candidate on pooled point MAE (38.18 MW). These windows have been
examined before; the test is retrospective, not a fresh blind trial.

**June–August 2026** is a nested slice by NZ target date: 4,416 half-hours,
799 high periods. At the pre-existing 20% warning threshold, false and missed
warnings are counted per half-hour, not distinct alarms or starts.

| Forecast | MAE | High MAE | High bias | WIS | High coverage | False / missed |
|---|---:|---:|---:|---:|---:|---:|
| Frozen V4 | 57.69 | 78.20 | −37.49 | 35.01 | 76.97% | 349 / 81 |
| Without weather | 55.87 | 79.08 | −55.37 | 32.98 | 85.36% | 296 / 72 |
| Weather, +8 h | 50.07 | 65.66 | −42.43 | 29.52 | 89.24% | 290 / 56 |
| Weather, +12 h | 50.80 | 65.58 | −42.47 | 30.12 | 89.11% | 291 / 57 |

At the previously identified winter peak (7 August, 07:30 NZST), demand
was 2,400 MW. The weather median was 2,395 MW versus 2,228 MW without
weather. This single case is illustrative, not typical of all high loads.

## Clock and estimation contract

- **Origin.** The target starts six hours after the nominal issue boundary.
  The most recent visible demand interval ends 150 minutes before that
  boundary. Weather and V5 fit cutoffs are five minutes before the boundary,
  matching the planned collector timing. These are simulated restrictions on
  revised historical data, not measured delivery delays. The V4 ledger is
  reproduced as published at its nominal issue time; it does not demonstrate
  that the V4 artifact was available five minutes early.
- **Temperature.** Use the latest archived 00 UTC run assumed available by
  the cutoff (initialization +8 hours or +12 hours). The target uses the
  containing UTC hour. Features include Auckland and Whangārei temperatures,
  site spread, six-hour heating degree hours below 18°C, squared deficits
  below 12°C, cooling above 22°C, and heating change since the last visible
  load interval's start. One-day and seven-day differences compare the same
  elapsed-UTC offsets from earlier forecast runs. Never substitute measured
  temperatures or a later run. A missing required forecast stops the replay.
- **Base.** One CatBoost RMSE model fits demand minus a three-week ramp from
  the [masked V4 feature builder](../src/v4/features.py). Use 36,207 eligible
  training rows from 2023 through May 2025 and freeze before June 2025.
  Fit labels must end at least seven elapsed days before the cutoff. This
  embargo also applies to each monthly update. It does not reconstruct
  actual revisions.
- **Monthly fit.** From November 2025, fit a standardized ridge correction
  (penalty 1,200; correction clipped at ±150 MW) at each NZ issue-month
  boundary minus five minutes. Expand from 10 October 2025; the start allows
  the prior-week weather lookup. All three specialists share identical base
  predictions, issue calendars, fit labels, scaling procedure, penalty and
  calibration algorithm. The control omits the weather features.
- **Conditional distribution.** For each corrected estimate, find the 384
  nearest earlier point predictions in MW among matured errors from the
  preceding 365 elapsed days. Add those signed errors to the estimate.
  Use quantiles at 5, 10, 25, 50, 75, 90 and 95 percent of these draws;
  risk = (draws ≥1,836 MW counted + 0.5) / 385. For June–October 2025 the
  reference forecasts are base-only; subsequent residuals use the correction
  available at their original issue, never a later refit. Nearby estimates
  can span seasons and regimes; no conditional coverage guarantee is implied.
- **Scoring.** Retain the V4 target embargoes at the panel boundaries.
  Score WIS as twice the mean pinball loss over seven quantiles. Report
  Brier, average precision and paired slot-weighted MAE differences with
  2,000 circular seven-day NZ calendar block draws. These pointwise 95%
  ranges reflect week-to-week variation in one replay, not new winters,
  model refit uncertainty or multiplicity adjustment.

## Reproduce offline

```sh
python -m pip install -r requirements-v4.txt
python -m src.v5.weather
python -m pytest -q tests/test_v5_weather.py
```

The tested temperature archive is [ECMWF via Open-Meteo](https://open-meteo.com/en/docs/single-runs-api),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), transformed to
two-site temperature and thermal features. See the [archive caveats](annual_weather.md)
including historical hindcasts and model changes. Actual operational release
times, future reliability and licensing of a live commercial feed require
separate verification. No production routing or dispatch is changed.

Experimental review used Kassis, T., Agarwal, V., He, Y., Patel, D., &
Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural
Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065).
