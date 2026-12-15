# Chronos-2 | A paired zero-shot benchmark

**Keep this candidate offline.** This study asks whether a frozen foundation
model can forecast Upper North Island (UNI) demand when recent readings are
missing. The primary comparison is the [V4 protocol](EXPERIMENT_PROTOCOL.md)
at 6 h with 5 missing half-hours. Predictions use the [official Amazon
Chronos-2 checkpoint](https://huggingface.co/amazon/chronos-2) with no
fine-tuning, calibration or retrieval. Neither the model nor its dependencies
enter the API or dashboard.

At a **6-hour lead with 150 minutes of load readings unavailable**, the
28-day demand-only model scored **49.78 MW MAE** against **84.01 MW** for
the v3 delayed fallback and **69.61 MW** for the stronger shifted ramp.
Chronos minus policy was −34.22 MW (paired 95% range −49.91 to −21.31).
Its nominal 90% interval covered only **82.95%** of observations. This
sample supports a delayed-feed experiment, not automatic promotion.

| Missing half-hours | 30 min | 1 h | 6 h | 24 h |
|---:|---:|---:|---:|---:|
| 0 | 23.89 / 21.40 | 26.59 / 24.64 | 48.73 / 43.36 | 53.12 / 40.56 |
| 1 | 29.41 / 80.64 | 31.11 / 77.88 | 50.68 / 84.01 | 53.93 / 78.56 |
| 5 | 36.03 / 80.64 | 38.39 / 77.88 | 49.78 / 84.01 | 55.47 / 78.56 |
| 7 | 41.68 / 80.64 | 43.43 / 77.88 | 51.64 / 84.01 | 58.86 / 78.56 |

MAE in MW, **Chronos demand-only, 28 days / v3 as served**. With timely
inputs, the v3 blend won at all four leads. Doubling the history to 56 days
lowered Chronos 24-hour MAE from 53.12 to 51.68 MW, still behind the blend.
With 14 days of history and no delay, 6-hour MAE moved from 52.50 MW
(demand only) to 48.50 (calendar) to 42.72 (calendar and forecast temperature).
With 150 minutes missing, the same ablation yielded **54.80 → 50.05 →
43.40 MW**. The weather variant improved the weighted interval score
(28.32 vs 30.09 MW for the 28-day demand-only model), yet its nominal 90%
coverage fell to 79.55%. A smaller average error is not a guarantee of
safe uncertainty estimates.

Only 11 of the 176 six-hour targets exceeded or met 1,836 MW, all in winter.
For the primary delayed model those cases averaged 109.24 MW absolute
error, compared with 201.18 MW for the fallback. November alone had 16 pairs,
zero such peaks and MAE 27.75 vs 34.44 MW. Re-test on a denser unseen period
and calibrate intervals on an earlier disjoint window before considering a
live shadow comparison.

## What was actually compared

* **Matched sample.** 176 issue times: January–November 2026, on the 5th, 12th,
  19th and 26th at 03:00, 09:00, 15:00 and 21:00 in Pacific/Auckland. Chosen
  before Chronos inference, sampled from the previously inspected
  [v3 replay](forward_results.md), not a fresh holdout. Dates within a month
  are a week apart and therefore share the same weekday; this is neither
  random nor proportionate to every production hour. Each contrast at a
  single lead has 176 pairs, not 12,672 independent observations.
* **Observation clock.** Issue `t` predicts demand for intervals **starting**
  at `t + h` for `h = 0.5, 1, 6, 24` hours. With `d = 0, 1, 5, 7` hidden
  half-hours, the latest visible load starts at `t − (d + 1) × 30 min`.
  Forecast the gap too, selecting zero-based positions `d + [1, 2, 12, 48]`.
  Use elapsed UTC for offsets and local time only for calendars and reporting.
  No cross-learning between tasks. An isolated forecast is checked against
  its batched equivalent within 0.02 MW.
* **History and references.** The primary demand-only history starts 28 × 48
  slots before issue and is truncated, never shifted back, when data are late.
  The real 12 December 2025 gap remains missing in four 28-day and twenty
  56-day contexts. The 56-day sensitivity needs more history than the service
  payload. Compare to the released blend for complete data and the median
  of four prior weekly target slots for delays. The [re-anchored ramp](lag_study.md)
  adds the mean of three prior weekly changes to the newest visible load.
  Replays simulate latency in final load data, not recorded market receipts.
* **Known covariates.** Hold history fixed at 14 days. Compare demand only,
  then add local hour and a weekend / national holiday flag, then add the
  [archived Auckland temperature forecast](annual_weather.md). For a valid
  half-hour `s`, use the latest daily 00 UTC initialization with
  `init + 8 h ≤ min(s, t)`, taking the hour containing `s`. No realized
  weather or later run enters the sequence. Eight hours is assumed, not
  verified publication latency. Weather: [ECMWF](https://www.ecmwf.int/) via
  [Open-Meteo](https://open-meteo.com/en/docs/single-runs-api),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), normalized
  hourly °C forecasts repeated at half-hourly resolution.
* **Score.** Median MAE, high-load MAE (actual ≥1,836 MW), 90% coverage,
  width and interval score, and weighted interval score (twice mean pinball
  loss for 0.05/0.10/0.25/0.50/0.75/0.90/0.95). Preserve the median;
  if needed, sort each tail separately and bound at the median. Uncertainty
  on MAE differences uses 2,000 paired seven-calendar-day circular block
  draws over NZ target dates, seed 20261214. Empty dates carry zero weight.
  November has only 16 origins. Winter (June–August) is nested. These ranges
  are descriptive, with no adjustment for multiple comparisons.

## Reproduce and verify

With normal project dependencies, verify input and prediction hashes, exact
forecast keys, actuals, reference policy and all reported metrics **offline**:

```bash
python -m src.models.v4_chronos_score
python -m pytest -q tests/test_v4_chronos.py
```

To regenerate forecasts, use a separate Python 3.12 environment. Only the
weights command needs network after installation. It downloads the pinned
config and ~478 MB safetensors file, verifies both SHA-256 digests and stores
them in the ignored `data/interim/` directory. No Hugging Face token, hosted
inference, remote model code or pickle checkpoint is required.

```bash
python -m venv data/interim/chronos-env
source data/interim/chronos-env/bin/activate  # PowerShell: data/interim/chronos-env/Scripts/Activate.ps1
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-chronos.txt
python -m src.models.v4_chronos_weights
python -m src.models.v4_chronos
python -m src.models.v4_chronos_score --write
python -m src.models.v4_chronos_score
```

On one shared i5-13600KF CPU (six Torch threads), local file verification
and model loading took 0.46 s after imports. The first demand-only 28-day
single-origin call took 277 ms; median of ten further calls was 259 ms
(range 180–638 ms). The 18 inference batches together took 321 s, excluding
feature generation and file I/O. There were zero crossings in the scored
quantiles. These timings are not service latency guarantees. Different
hardware or library builds may produce small floating-point changes.

[Paired predictions](../reports/v4_chronos_predictions.csv.gz) ·
[Scores](../reports/v4_chronos.csv) ·
[Run manifest and timing samples](../reports/v4_chronos_run.json) ·
[Chronos-2 paper](https://arxiv.org/abs/2510.15821)
