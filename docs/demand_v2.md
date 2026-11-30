# Issue-time demand replay

The v2 experiment asks how well one can forecast the Upper North Island's **mean
MW over a future half-hour** from completed demand periods and a calendar. It
uses the final historical demand snapshot as a proxy for earlier observations.
It assumes an interval's value becomes available at its end. The EMI report
does not supply original publication times or revisions, so this is a
delay-aware replay under an explicit assumption, not a live-feed backtest.

## Protocol

If a forecast is issued at 09:00 and the horizon is one hour, its latest input
covers 08:30–09:00 and its target covers 10:00–10:30. Targets become eligible
for training/calibration at **10:30**. Features include recent completed-load
levels and changes, moving means/counts, target-local calendar variables and the
four-week baseline. Historical weather and final settlement prices are excluded
from v2 demand inputs.

The baseline adds the current completed load to the mean of the historical
changes from that origin to the target at the same offsets one to four weeks
ago. Weekly offsets are 336 half-hours in elapsed UTC, which keeps repeated
ticks distinct but can move by one wall-clock hour across a DST change.
If the current load or all historical changes are missing, the fallback uses
the median available past weekly target, then the most recent completed load.
Histogram boosting handles feature NaNs; missing targets are never imputed.

The models and time boundaries are fixed. Three direct
HistGradientBoostingRegressors per horizon use quantile loss at 0.05, 0.50,
0.95. Calibrating a symmetric interval from absolute median errors gives a
fixed-width reference. A separate band uses the conditional lower and upper
quantiles, expanded to enclose the median if estimates cross. The calibrated
band expands those endpoints by the nonnegative 90% calibration order
statistic of max(lower − actual, actual − upper). Raw and calibrated bands
can coincide if the calibration sample already had adequate coverage.

| Stage | NZ local dates | Rule |
|---|---|---|
| Fit | Through 31 Dec 2024 | Only rows whose labels have matured by the boundary |
| Calibrate | 1 Jan–30 Jun 2025 | Issue and label maturity are both inside the window |
| Historical evaluation | 1 Jul–31 Dec 2025 | Same boundary purge; previously inspected period |
| Frozen-model extension | Available slots during 2026 | Same fitted parameters, calibration and training threshold |

Coverage and interval scores refer to the same matched rows. The denominator
`eligible` counts origins with an observed target, after the split-boundary
purge. `observations` also requires an available baseline. Recent observed
loads can enter later predictions throughout evaluation. The estimators and
interval calibration do not update. High-load diagnostics compare outcomes or
forecast medians with the 95th percentile of observed training targets;
the outcome-based subgroup is identifiable only after each target.

## Historical evaluation

| Horizon | Paired slots | Forecast MAE (MW) | Baseline MAE (MW) | Calibrated coverage | At actual high load |
|---|---:|---:|---:|---:|---:|
| 30 min | 8,827 | 17.76 | 22.40 | 87.2% | 84.4% |
| 1 h | 8,826 | 22.77 | 30.19 | 87.3% | 82.8% |
| 6 h | 8,816 | 43.26 | 68.69 | 85.8% | 78.0% |
| 24 h | 8,780 | 45.63 | 54.98 | 87.2% | 75.4% |

The nominal coverage is 90%. The one-hour calibrated band raised coverage
at actual high load from 59.4% to 82.8% across 604 observations, while average
width increased from 83.47 to 114.52 MW. Its interval score worsened from
149.84 to 153.64 (lower is better), while the corresponding score improved
for the 6 h and 24 h bands. Score penalizes average width plus 20 times
distance outside the band. These outcomes show the coverage/width tradeoff.
Temporal dependence, publication delays and drift limit operational interpretation.

## Frozen forward evaluation: January–October 2026

The first [forward run](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/runs/46332755285)
fetched 14,592 half-hours from ten monthly EMI exports. No demand values were
missing. The training window, calibration residuals and model settings were
unchanged. All four point forecasts beat their matched four-week baseline.

| Horizon | Matched periods | Model MAE (MW) | Ramp MAE (MW) | Nominal 90% band coverage |
|---|---:|---:|---:|---:|
| 30 min | 14,591 | 22.57 | 25.98 | 80.3% |
| 1 h | 14,590 | 27.85 | 33.41 | 81.2% |
| 6 h | 14,580 | 43.93 | 67.36 | 85.0% |
| 24 h | 14,544 | 48.34 | 60.45 | 85.2% |

The one-hour point forecast reduced MAE by 16.7%, down from 24.6% on 2025 H2.
Coverage also fell from 87.3% to 81.2%. The frozen interval is too narrow on
this period; it has **not** been tuned against the forward results. This is a
historical replay using final EMI observations, not an observed live-service trial.
The [snapshot manifest](../data/snapshots/uni_demand_2026_jan_oct.csv.manifest.json)
preserves the ten source URLs, retrieval times and checksums.

## Reproduce

From the repository root in the Python 3.12 project environment:

```bash
python -m src.pipeline replay
python -m pytest -q tests/test_demand_v2.py
```

The pipeline command above reproduces both published periods from the pinned
snapshots. To run **only** the original period use `python -m src.models.demand_v2`.
Alternatively, choose
any half-hourly version with UTC interval-start timestamps and mean MW:

```bash
python -m src.models.demand_v2 --input-demand data/processed/aligned.csv
python -m src.models.demand_v2 --extra-demand /path/to/later-demand.csv.gz
```

Both inputs require `timestamp_utc,demand_mw`. A supplement must start after
the base snapshot; timestamps must be unique half-hours. Chronological gaps
become missing slots. The reproducible result files are
`reports/demand_v2_metrics.csv` and `data/processed/demand_v2_predictions.csv.gz`.
The latter stores the calibrated interval and point forecast for the dashboard.
With an extension, read the first and last target timestamps from the metrics to
determine how much of 2026 was evaluated.
