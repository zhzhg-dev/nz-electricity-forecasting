# Forecast-vintage weather ablation

This study compares 6 h and 24 h UNI demand forecasts on the **same issue times**.
It uses completed demand, the v2 calendar/ramp features, and a controlled sequence
of additions: no weather, Auckland forecast temperature, then Auckland plus
Whangārei forecast temperature. The two sites are point proxies for conditions
in the upper North Island. No area or population weights are implied.

```bash
python -m src.models.weather_study fetch --start 2025-10-01 --end 2025-12-31 --lag-hours 8 --output data/raw/weather_vintages.csv.gz --provenance reports/weather_provenance.json
python -m src.models.weather_study evaluate --archive data/raw/weather_vintages.csv.gz --split-date 2025-12-01 --output reports/weather_study.csv
python -m pytest -q tests/test_weather_study.py
```

The fetcher samples the 00:00 UTC ECMWF IFS run every four days (one request
for both coordinates per run). Starting on 1 October 2025 avoids the earlier
hindcast portion of the archive; earlier 9 km runs can be retrospective
recomputations. The protocol samples successive weekdays. It does not measure
all-slot service quality or span all seasons. Broaden both windows before
interpreting season-specific gains. Each matched cohort uses the same model
budget, load features, dates and rows for all three model variants. Compare
paired MAE; the number of distinct test runs is reported to distinguish
independent weather initializations from half-hour observations.

The archive's run field identifies model initialization. Historical exact public
arrival times are not supplied. The default availability field is an explicit
**eight-hour delay scenario from initialization**, not an observed release time.
The provider describes typical global-model delays of four to six hours; results
should be repeated with longer delays as a sensitivity check. If verified
availability timestamps are available, provide those in a CSV with columns
`site,init_utc,available_utc,valid_utc,temperature_c` to the evaluate command.
Store all timestamps in UTC. Site names are `Auckland` and `Whangarei`.

Both sites must come from the same initialization; the later of their availability
times must be at or before the demand forecast issue. The newest eligible run
must be at most 36 h old. At a half-hour target, use its containing full-hour
temperature forecast. Missing forecast hours are excluded in every variant.
The fit uses only targets whose observed half-hour has ended by the split.
The input demand is a final-history snapshot under the stated interval-end
availability assumption. The fetch step fails on unsuccessful requests; it
does not substitute historical observations. Local results require successful
retrieval or a supplied vintage archive.

The [GitHub Actions workflow](../.github/workflows/weather-study.yml) runs with
read-only repository permissions on relevant pushes to main or manual dispatch.
On success the summary presents matched MAEs and distinct test runs, and the
30-day artifact includes the normalized archive, metrics, demand checksum,
commit, and a per-request provenance manifest. This records the exact Single Runs
URL (including `models=ecmwf_ifs` and the UTC `run`), retrieval time, response
hash, and returned grid coordinates. The JSON API does not separately echo
model identity or publication time. The parser checks both returned locations,
UTC, Celsius, and the contiguous hourly grid beginning at the requested run.
Weather data attribution: ECMWF, via Open-Meteo.

## December 2025 matched results

[Actions run 46332755266](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/runs/46332755266)
evaluated commit `b275fcb` against 23 archived model initializations. Within
each horizon, all four columns below score the same UNI issue times. Lower
mean absolute error (MW) is better. [Full-precision results](../reports/weather_2025_dec.csv).
The [source manifest](../reports/weather_2025_dec_sources.json) identifies the model, individual archived requests, response checksums, and the returned grids.

| Lead | Matched test slots | Test initializations | Four-week ramp | No weather | Auckland | Auckland + Whangārei |
|---|---:|---:|---:|---:|---:|---:|
| 6 h | 449 | 8 | 58.06 | 57.42 | 54.18 | 54.16 |
| 24 h | 450 | 8 | 40.01 | 38.47 | 37.32 | 36.55 |

Both-site temperatures reduced MAE by 3.26 MW at 6 h and 1.92 MW at 24 h
versus the no-weather learner. The extra site added only 0.03 MW beyond
Auckland alone at 6 h, compared with 0.77 MW at 24 h. These are descriptive
differences for eight December test initializations under the +8 h availability
assumption. They do not establish the same gain in another season, and these
sparse-cohort MAEs are not comparable with the full-period dashboard MAEs.
The run's original metrics CSV SHA-256 is
`6a6476ed440473b1f63d621169aa2788d4e371cb3936eea1a2c3cf67ded3f58f`.

Source: [Open-Meteo Single Runs API and run timing](https://open-meteo.com/en/docs/single-runs-api)
and [ECMWF data availability](https://open-meteo.com/en/docs/ecmwf-api).
