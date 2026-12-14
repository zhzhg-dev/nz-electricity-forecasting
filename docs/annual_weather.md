# Does archived temperature help across a full NZ year?

For Upper North Island (UNI) half-hourly demand, adding the Auckland temperature
forecast reduced annual mean absolute error (MAE) by **8.43% at 6 h** and
**9.42% at 24 h** versus the same learner without weather. Most of the gain
came in winter. Adding Whangārei did not show a clear further benefit.
This is a retrospective feature comparison, not a deployed forecast or a
comparison with the frozen v2 champion.

## Results

Target intervals start from 1 December 2025 through 30 November 2026 in
Pacific/Auckland. All models cover the same **17,520** target intervals at
each lead. One final demand reading is absent (12 December 2025, 14:00 UTC);
its prediction is retained and **17,519** intervals contribute to every
annual score. The same dates are used under both assumed weather delays.

| Assumed delay | Lead | Four-week ramp | No weather | Auckland | Both sites | Auckland minus no weather, paired 95% range |
|---|---:|---:|---:|---:|---:|---:|
| +8 h | 6 h | 63.99 | 50.02 | 45.80 | 46.29 | −4.22 [−5.78, −2.64] |
| +8 h | 24 h | 57.58 | 54.05 | 48.96 | 49.02 | −5.09 [−7.51, −3.02] |
| +12 h | 6 h | 63.99 | 50.02 | 45.86 | 45.99 | −4.16 [−5.69, −2.66] |
| +12 h | 24 h | 57.58 | 54.05 | 48.64 | 49.02 | −5.41 [−7.72, −3.42] |

All errors and differences are MW. Negative differences favour the added
feature. At +8 h, the incremental difference for Whangārei versus Auckland
alone was +0.49 MW [−0.11, +1.09] at 6 h and +0.06 MW [−0.40, +0.58] at
24 h. Both ranges include zero. The +12 h check tests sensitivity to slower
availability, not whether delaying an actual forecast improves it.

| NZ season | Auckland minus no weather, 6 h | Auckland minus no weather, 24 h |
|---|---:|---:|
| Summer (Dec–Feb) | −3.13 | −4.53 |
| Autumn (Mar–May) | −1.77 | −1.83 |
| Winter (Jun–Aug) | −10.45 | −13.26 |
| Spring (Sep–Nov) | −1.45 | −0.69 |

Under +8 h, the differences favoured Auckland in 12 of 12 target months at
6 h and 11 of 12 at 24 h. September 2026 was worse by 0.25 MW at 24 h.
August alone improved by 24.10 MW at that lead. One observation of each
season, increasing training size and changes in the upstream weather model
limit generalisation. [All monthly and seasonal results](../reports/annual_weather.csv)
and [slot-level predictions](../reports/annual_weather_predictions.csv.gz)
include the periods and variants that did not improve.

## What was available at issue?

1. **Demand.** The same checksum-verified [UNI snapshots](../data/snapshots/)
   and [v2 feature builder](../src/models/demand_v2.py) provide lagged load,
   rolling statistics, weekly ramp and target-local calendar variables. An
   issue at time t knows demand only through the half-hour ending at t.
   Final history is used; real publication delays and revisions are not
   reconstructed.
2. **Weather.** Use one 00 UTC ECMWF IFS initialization per day from
   1 October 2025 to 30 November 2026. The edition is selected by the API
   run parameter; model identity is requested but not separately echoed.
   A run is assumed available 8 h after initialization (12 h in the stress
   test). These are scenarios, not measured release times. Pick the newest
   eligible daily run at most 36 h old with both sites present for the UTC
   hour containing the target. No observations, interpolation across missing
   hours or future runs fill gaps. Auckland and Whangārei are point proxies,
   not population-weighted temperatures.
3. **Completeness.** 426 runs × 96 hours × 2 sites = 81,792 archive rows.
   There are 46 missing values, all at hours +73 through +95 of the 11 June
   2026 run, outside the required weather leads. Both arrival scenarios
   have weather for every test slot. Each uses 366 distinct initializations
   across the year; adjacent half-hours share weather inputs.
4. **Training.** For each horizon, refit at the first issue for each NZ
   target month. For example the first 24 h issue for December is 00:00 NZDT
   on 30 November. Only labels whose interval has **ended** by that instant
   may enter training. Expand from the October–November warm-up; never
   reshuffle time. All three variants and both delay scenarios share the
   same training and scoring rows. The first fits use 2,853 and 2,781 rows
   for 6 h and 24 h respectively. Earlier demand can supply lag features.
   Each squared-error histogram gradient booster uses 125 iterations, 31
   leaves, rate 0.08, L2 0.2, seed 42 and no early stopping. This isolates
   weather from changes to model type or training budget.
5. **Uncertainty.** For each annual comparison, draw 2,000 circular moving
   block bootstrap samples of seven consecutive NZ dates with replacement
   (seed 42), trimming each to 365 days. Divide the sum of paired differences
   in absolute errors by the number of scored half-hours in the draw. This
   preserves local 46/50-slot daylight-saving days and the missing label.
   The 2.5th and 97.5th percentiles describe variation within this replay,
   conditional on fitted predictions. They omit refit uncertainty and
   long-term drift; no multiple-comparison adjustment is made.

The [earlier December experiment](weather_study.md) sampled every fourth
day and grouped by issue rather than target date. Its scores and the
dashboard's frozen-model scores are not like-for-like baselines here.

## Reproduce

Run from the project root with the pinned dependencies. Both commands
below are offline. The tests independently check the clock boundary, DST,
shared eligibility, archive integrity and saved scores.

```bash
python -m src.models.annual_weather evaluate
python -m pytest -q tests/test_annual_weather.py tests/test_weather_study.py
```

Optional source rebuild: `python -m src.models.annual_weather fetch` writes
the [normalized archive](../data/snapshots/weather_year.csv.gz) and
[request manifest](../data/snapshots/weather_year.manifest.json). On an empty
cache it makes 426 two-location requests, with three paced workers and
bounded retries. It reuses validated responses in `data/raw/weather_year/`.
The manifest records URLs, retrieval times, returned coordinates and response
hashes. Provider revisions and response timing fields can change hashes;
use the committed snapshot for exact input identity.

Weather data: [ECMWF](https://www.ecmwf.int/) via
[Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Extracted hourly
2 m forecast temperatures (°C), reshaped by site and normalized to UTC.
The provider describes early IFS hindcasts and a model-cycle change in
May 2026; the archive is not evidence of what an operational user received.
Observe the [Open-Meteo API terms](https://open-meteo.com/en/terms) when
refetching.

## Does the benefit transfer to frozen v3?

**Not consistently.** As a retrospective cross-check, average the saved v3
point forecast with the monthly Auckland model (+8 h), 50:50, without tuning.
The control averages v3 with the same monthly learner trained without weather.
The weather mix beats that control on all six slices, but not v3 alone at both
leads. For example, in January–October it reduces MAE by 3.03 and 3.56 MW
versus the control, yet moves MAE by only −0.65 and +0.14 MW versus v3.

| 2026 period | Lead | Matched slots | v3 | v3 + no weather | v3 + Auckland | Auckland mix minus v3, paired 95% range |
|---|---:|---:|---:|---:|---:|---:|
| Jan–Oct | 6 h | 14,580 | 38.51 | 40.89 | 37.86 | −0.65 [−1.79, +0.46] |
| Jan–Oct | 24 h | 14,544 | 43.88 | 47.58 | 44.01 | +0.14 [−1.49, +1.70] |
| Nov | 6 h | 1,428 | 30.46 | 29.34 | 28.75 | −1.71 [−2.88, −0.72] |
| Nov | 24 h | 1,392 | 30.29 | 31.75 | 31.23 | +0.94 [−0.69, +2.50] |
| Winter | 6 h | 4,416 | 48.82 | 54.07 | 48.21 | −0.61 [−2.92, +1.46] |
| Winter | 24 h | 4,416 | 61.08 | 66.40 | 58.44 | −2.64 [−6.96, +0.70] |

The [comparison](../reports/weather_bridge.csv) is in MW and includes paired
ranges against **both** references. It requires a one-to-one inner join on
UTC issue, lead, UTC target start and actual MW, retaining every 6 h and
24 h [forward forecast](../data/processed/forward_predictions.csv.gz).
The first two windows inherit v3's issue and target-end boundaries. Winter is
the subset of January–October with June–August NZ target dates, not a third
independent holdout. The forward study's seven-date circular block procedure
uses 2,000 draws (seed 20261214) within each window. November contains only
30 days; ranges are descriptive, not adjusted for multiple comparisons.
The analysis uses previously examined periods and does not change v3.

```bash
python -m src.models.weather_bridge
python -m pytest -q tests/test_weather_bridge.py
```
