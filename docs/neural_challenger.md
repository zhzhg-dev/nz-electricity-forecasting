# Four-horizon UNI neural challenger

Does a neural network improve on the four-week seasonal ramp when it sees only
completed loads and the calendar? This model predicts **the ramp's error** in MW
for 30 minutes, 1 hour, 6 hours and 24 hours simultaneously, then adds the
correction to each lead's own ramp forecast. It is a point predictor; uncertainty
calibration and model combination are separate from fitting the network.

## What was frozen

- **Information at issue.** An issue at 09:00 can use the average demand over
  08:30–09:00. Its one-hour target covers 10:00–10:30, and that label matures
  at 10:30. The EMI snapshot contains historical values, not original delivery
  timestamps. Availability at period end remains a simulation assumption.
- **Shared history.** The 52 inputs include completed load levels, load changes,
  trailing means, annual phase, and target-local calendar features. For each
  lead, the network also sees the [v2 ramp](demand_v2.md), the previous week's
  target level and changes at comparable earlier times. At the 24-hour lead
  the previous day's target would start at issue time and is unavailable,
  so the daily comparison uses **two** days earlier. Elapsed UTC offsets can
  differ from wall-clock offsets at daylight-saving changes.
- **Training.** All four observed target periods must end by 00:00 NZ time on
  1 January 2025; all four ramp anchors must exist. This leaves 34,831 training
  rows in the pinned history. Feature medians, means and scales, and residual
  means and scales, use only these rows. There is no target imputation.
  Missing input features use the fitted medians. The first grid row has no
  past load; its fallback anchor uses a training median and is never scored.
- **Estimation.** Each network has two shared ReLU layers (64, 32 units) and
  four linear outputs. Adam uses learning rate 0.002, batch size 256, L2
  parameter 0.01 and 35 epochs, without early stopping. Forecasts are averaged
  over seeds 42, 314 and 2718. The seeds are not three independent test sets.

The [earlier regional comparison](regional_study.md) motivated the UNI-only
candidate. That study's MAEs do not apply to this model: here the feature
set, loss target, architecture and forecast horizons differ. Compare point
errors on the **same observed issue–target pairs**. The 2025 and January–October
2026 periods were previously inspected, so comparisons on them are retrospective.

## Reproduce

From the repository root, with the project environment installed:

```python
from src.config import ROOT
from src.models.demand_v2 import load_demand
from src.models.neural_challenger import FIT_END, neural_forecasts

snapshots = ROOT / "data/snapshots"
demand = load_demand(snapshots / "uni_demand_2023_2025.csv.gz",
                     snapshots / "uni_demand_2026_jan_oct.csv.gz")
forecast = neural_forecasts(demand)
print(forecast.loc[FIT_END:].head())
```

The index is UTC issue time. Columns `1, 2, 12, 48` are elapsed half-hour
steps to the start of the predicted period. The API preserves the full grid for
alignment; rows before `FIT_END` are fitted values, not out-of-sample forecasts.
Run `python -m pytest -q tests/test_neural_challenger.py` to check label maturity,
lag alignment, future perturbation, deterministic fitting and missing data.
