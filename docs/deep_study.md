# Can a compact transformer beat the existing UNI blend?

**No, in this CPU budget.** The released tree + residual MLP had lower mean
absolute error (MAE) in all eight comparisons. The compact Temporal Fusion
Transformer (TFT) did improve on the historical four-week ramp in all eight,
and PatchTST did in seven. Keep the blend as the default. This is a comparison
of complete forecasting recipes, not evidence that one architecture always wins.

## Paired retrospective results

MAE in MW, smaller is better. Both 2026 periods had already been inspected
in the [forward study](forward_results.md); neither is a fresh test for these
challengers. All models are scored on the same timestamp/lead pairs.

| NZ period | Lead | Cases | Ramp | Released blend | PatchTST | TFT |
|---|---:|---:|---:|---:|---:|---:|
| Jan–Oct | 30 min | 14,591 | 25.98 | 18.97 | 21.53 | 21.24 |
| Jan–Oct | 1 h | 14,590 | 33.41 | 23.14 | 26.04 | 26.06 |
| Jan–Oct | 6 h | 14,580 | 67.36 | 38.51 | 42.93 | 45.03 |
| Jan–Oct | 24 h | 14,544 | 60.45 | 43.88 | 48.43 | 52.37 |
| Nov | 30 min | 1,439 | 26.23 | 24.04 | 26.50 | 25.92 |
| Nov | 1 h | 1,438 | 30.12 | 26.94 | 30.02 | 27.89 |
| Nov | 6 h | 1,428 | 45.01 | 30.46 | 36.47 | 36.48 |
| Nov | 24 h | 1,392 | 41.24 | 30.29 | 36.20 | 36.63 |

At 1 h in November, TFT lost 0.95 MW versus the blend (paired 95% bounds
+0.41 to +1.63 MW); PatchTST lost 3.08 MW (+1.85 to +4.31). Bounds in the
[score table](../reports/deep_study.csv) use 2,000 paired circular seven-day
block resamples of NZ target days, preserving slot weights. Positive deltas
mean **higher** error than the blend. Intervals are descriptive, not corrected
for multiple comparisons or uncertainty from fitting. Overlapping origins,
horizons and a single month of roughly four weeks limit independent evidence.

## Exactly what was trained

- Input: [checksummed UNI snapshots](../data/snapshots) on a UTC half-hour
  grid. At issue `t`, the latest load spans `[t−30 min, t)`; lead `h` refers to
  the **start** of the target interval. All four target intervals must be
  observed and finished by 1 January 2025, 00:00 NZ time for training.
  Neither model refits. Each retrospective issue can use newly completed
  loads, assuming no publication delay; these are not vintage market feeds.
- Both models use 34,448 training origins. Each window has 48 completed
  readings of load, its 48-slot change and its 336-slot change. Forward-fill
  historical load only; discard incomplete initial windows. At each lead,
  supply NZ time-of-day sine/cosine, weekend and holiday flags, scaled lead,
  the forecast ramp, and comparable past-day and past-week ramps. Missing
  ramp features use zero; no target is imputed. At 24 h the day comparison
  looks back two days so the issue slot cannot enter it. Feature and residual
  scales use training windows only.
- The [two networks](../src/models/deep_networks.py) predict standardized
  residuals around the existing four-week anchor. Each produces four direct
  forecasts, optimizing mean absolute error on the **scaled** residuals.
  Neither outputs an uncertainty interval.
- **PatchTST**, adapted from [Nie et al.](https://arxiv.org/abs/2211.14730):
  11 overlapping eight-slot patches per channel, stride four, learned
  positions, one shared channel-independent two-head transformer encoder.
  Flatten then combine the channel representations and known variables in
  a late-fusion head. Global training scales replace per-window normalization;
  no masked pretraining or decomposition.
- **TFT**, adapted from [Lim et al.](https://arxiv.org/abs/1912.09363):
  separate past and future variable selection, LSTM encoder/decoder,
  gated residual networks, two-head causal attention with shared values and
  averaged weights. One region means no static context. The decoder steps
  through just four ordered leads, not every intervening half hour, and
  estimates a median only. These are compact adaptations, not reproductions
  of either paper's experiments.
- Fixed budget for each: width 16, seed 20261215, batch 256, six epochs,
  AdamW at 0.002 with gradient norm capped at 1. No architecture search,
  early stopping or selection on 2026. The incumbent uses different features,
  a three-seed ensemble and 2025-selected blend weights. Training loss was
  still decreasing at epoch six; the budget does not establish convergence.

## Costs and verification

Four CPU threads, PyTorch 2.10.0+cpu on Windows. Times are one run excluding
preprocessing, optimizer setup, scoring and disk I/O, not endpoint latency.
Predictions cover 16,030 distinct issues and 64,002 eligible issue/lead pairs;
both issue and target must fall inside the period.

| Model | Parameters | Train | Batched inference |
|---|---:|---:|---:|
| PatchTST | 6,081 | 8.98 s | 0.10 s |
| TFT | 26,181 | 31.65 s | 0.50 s |

From the repository root in a separate Python 3.12 environment:

```sh
python -m pip install -r requirements-deep.txt
python -m src.models.deep_study
python -m pytest -q tests/test_deep_study.py
```

The normal project environment needs no torch to reconcile the
[saved predictions](../reports/deep_study_predictions.csv.gz) with the
[released replay](../data/processed/forward_predictions.csv.gz) using
`issue_utc` and `horizon_hours`. Both files use six-decimal MW precision.
The two optional tests check the information cutoff and neural mechanics.
[Run metadata](../reports/deep_study_run.json) records versions, training
losses and wall times. Different libraries and CPUs can change last digits
or optimization trajectories. For a new comparison, vary seeds and history
lengths on a development period and freeze the contenders **before** the
next unseen season.

Design and evidence-review workflow: Kassis, T., Agarwal, V., He, Y., Patel,
D., & Brueckner, A. M. (2026), [Scientific Agent Skills: A Library of
Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065).
This supports the evaluation procedure, not the empirical scores.
