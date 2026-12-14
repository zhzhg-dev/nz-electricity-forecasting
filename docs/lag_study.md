# How much does a delayed demand feed cost?

**Do not serve the raw blend when the newest reading is missing.** In the
November 2026 replay, hiding just that half hour increased the six-hour
blend MAE from 30.46 to 130.01 MW. The median of the four prior weekly
target slots scored 35.51 MW. That simple fallback beat the delayed blend
in all 12 lead × delay comparisons. This is a **simulated information
delay**, not an estimate of actual market publication times or API latency.

## What the service would return

MAE in MW on identical issues within each lead. Columns marked +1, +5 and
+7 are the **raw** blend after removing that many most recent half-hour
readings. The last column is the chosen delayed policy for all three delays.

| Lead | Cases | Prompt blend | +1 | +5 | +7 | Delayed seasonal fallback |
|---|---:|---:|---:|---:|---:|---:|
| 30 min | 1,439 | 24.04 | 47.14 | 46.92 | 47.22 | 35.34 |
| 1 h | 1,438 | 26.94 | 56.13 | 55.04 | 55.60 | 35.37 |
| 6 h | 1,428 | 30.46 | 130.01 | 109.73 | 109.79 | 35.51 |
| 24 h | 1,392 | 30.29 | 52.27 | 54.74 | 53.40 | 35.40 |

[Operations](../src/operations.py) labels each issued point with its
`policy` and exposes `served_mw` separately from the raw research forecasts.
If the latest slot is absent, the registry's baseline switches from the
current-load ramp to a seasonal median when weekly references exist.
The [full results](../reports/lag_study.csv) report this policy as
`served_mae`. It was chosen **after** seeing this retrospective study;
it is not independently validated. It avoids a large observed failure,
but is not optimal in every cell. For example, when one slot was missing
the six-hour tree alone scored 32.26 MW, and the one-hour reanchored ramp
scored 33.47 MW.

Missing the newest slot removes current-load changes and ramp inputs.
The anchor changes and the MLP receives its training-time feature medians
for missing inputs. At six hours the blend gives 85% weight to the neural
component. The tree-only result suggests the large six-hour deterioration
is concentrated in that component; it does not isolate which imputation or
feature is responsible. More missing readings need not increase MAE
monotonically when the model sees different missing-feature patterns.

## Replay contract

- Train [the registry bundle](../src/models/registry.py) once from labels
  completed by midnight 1 January 2025 NZ time. Keep its tree medians,
  residual ensemble and blend weights fixed. Reconcile the prompt tree
  and blend against all 5,697 published November issue/lead pairs.
- For every issue independently, mask 0, 1, 5 or 7 latest slots in an
  otherwise complete 1,345-slot history. This corresponds to the last
  available interval ending 0, 30, 150 or 210 minutes before issue.
  Targets and leads **do not move**. The batched implementation checks
  the first, middle and last request of each scenario against direct
  registry calls. [Tests](../tests/test_lag_study.py) compare every model
  feature to literal truncated windows.
- Controls: persistence repeats the most recent visible load. Seasonal
  uses the median at the same target offset 1–4 elapsed weeks earlier.
  The lag-aware ramp adds the mean historical change from the **last
  visible** origin to the target for the past three weeks. Using a fourth
  week's origin would exceed the service history after a delay.
- Delta = raw delayed blend MAE minus prompt blend MAE. Bounds use 2,000
  paired circular seven-day block resamples of Auckland target days.
  With one missing slot the six-hour increase was +99.55 MW (descriptive
  95% bounds +95.93 to +103.10). One spring month contains only about
  four non-overlapping weeks. This test does not cover winter peaks,
  intermittent internal gaps, revisions, or actual vintage availability.
  Validate the frozen fallback prospectively with arrival timestamps.

Run from the repository root with the standard dependencies:

```sh
python -m src.models.lag_study
python -m pytest -q tests/test_lag_study.py
```
