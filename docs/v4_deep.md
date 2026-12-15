# V4 sequence challengers: when does stale demand matter?

**Investigate a delayed-feed challenger; do not replace the prompt-feed model on this evidence.**
With the newest observations available, the V3 blend had lower pooled mean absolute error
(MAE): 30.83 MW versus 31.71 for N-HiTS and 32.45 for PatchTST. N-HiTS won only four
of eight period/lead comparisons, PatchTST two. With the newest observations removed,
both ensembles beat the V3 seasonal fallback **and** the simple lag-adjusted ramp
in all 24 period/lead/delay comparisons. The substantially smaller gains in November
argue against extrapolating the earlier period's magnitude.

MAE in MW, weighted by eligible issue/lead pairs within each row. Lower is better.
The [full table](../reports/v4_deep.csv) separates the four horizons.

| NZ period | Missing slots | V3 policy | Lag ramp | N-HiTS | PatchTST |
|---|---:|---:|---:|---:|---:|
| Jan–Oct 2026 | 0 | 31.11 | 46.40 | 32.15 | 32.89 |
| Jan–Oct 2026 | 1 | 76.51 | 50.38 | 33.85 | 34.54 |
| Jan–Oct 2026 | 5 | 76.51 | 61.23 | 38.24 | 39.19 |
| Jan–Oct 2026 | 7 | 76.51 | 64.60 | 39.68 | 41.02 |
| Nov 2026 | 0 | 27.91 | 36.31 | 27.23 | 27.91 |
| Nov 2026 | 1 | 35.40 | 38.36 | 28.13 | 28.63 |
| Nov 2026 | 5 | 35.40 | 44.16 | 30.33 | 30.86 |
| Nov 2026 | 7 | 35.40 | 45.44 | 30.68 | 31.33 |

For example, with seven missing slots at a 6 h lead in November, N-HiTS scored
29.58 MW against V3's 35.51 MW (paired difference −5.93 MW; 95% bounds −9.53 to
−2.49). At 24 h the difference was −1.79 MW (−4.69 to +0.91), compatible with
either direction. The score file uses challenger minus V3 absolute loss: negative
favors the challenger. Bounds resample NZ target days in circular seven-day blocks
2,000 times with slot weights. They are descriptive: November covers only about
four weeks, and intervals do not adjust for multiple comparisons, seed variability
or hyperparameter search. The three seeds share training data and are not independent
test periods. Compare against other lag-aware contenders on fresh, timestamped data
before operational use; these networks make point predictions only.

## Additional tree-only control

After the policy comparison, we also scored the existing V3 median tree on the
same masked requests. This is a **post-hoc diagnostic**: no neural fit or selection
was changed. The tree alone is not the production policy or a new lag-trained model.
Both ensembles had lower MAE than this tree in all 32 comparisons. Of 24 delayed
comparisons, the paired upper bound was below zero in 23 for N-HiTS and 21 for
PatchTST. Weighted equally across the three simulated delays, the pooled MAEs
were 76.28 MW for the tree, 36.59 for N-HiTS and 37.54 for PatchTST. Do not treat
that mixture of synthetic delays as an estimate of real-world performance.

The [tree ledger](../reports/v4_tree_predictions.csv.gz) retains all 256,008 keys
(`delay_slots` corresponds to `missing_slots` in the neural ledger). The
[paired results](../reports/v4_deep_tree.csv) use the same sign convention against
the tree. A missing reading at 2025-12-12 14:00 UTC lies inside some January
history windows. We preserved the gap, including its effect on the weekly count and
median. The [replay script](../src/models/v4_deep_tree.py) checks real registry
requests where that gap affects weekly features, every prompt tree forecast against
the release, and every November forecast against the earlier delay simulator.

## Timing and controls

- The [released comparison](forward_results.md) has 16,030 distinct issue times and 64,002
  eligible issue/lead pairs. Score each pair with 0, 1, 5 and 7 trailing observations removed
  (0, 30, 150 and 210 minutes of extra delay). This generates 256,008 forecasts per
  model, **not** 256,008 independent observations. The 2026 periods were already examined;
  these are retrospective stress tests on final snapshots, not measured publication lags.
- All feature addresses use elapsed half-hours on the UTC grid. At issue `t` with `d`
  missing slots, the last visible reading starts at `r = t − 1 − d`. Forecast the
  30-minute mean **starting** at `t + h` for `h ∈ {1, 2, 12, 48}`. NZ local clock
  features can use the known future calendar. Never read demand at or after `t − d`.
- **V3** uses the released blend with no missing tail and the median of available readings
  at `t + h − 336w` for weeks 1–4 otherwise. It skips missing analogues. The additional
  **lag ramp** control uses the latest visible MW plus the average difference between
  `t + h − 336w` and `r − 336w` for weeks 1–3. A fourth ramp would exceed the 1,345-slot
  service history when delayed. Historical gaps for the networks and lag ramp use only
  bounded forward fill. The same V3 fallback is repeated at all positive delays by design.
- Use all four observed targets ending by 1 Jan 2025 NZ time for training (33,487 origins
  after warm-up). Validation issues start on that date and targets end by 1 July 2025
  (8,599 origins). Never impute targets or fit on validation data. The models are frozen
  for the replay but may read newly completed observations subject to each delay.

## What changed from the [one-day study](deep_study.md)

Both networks receive 336 visible half-hour readings, ending at `r`. The shared covariates
include NZ calendar and holiday features, the simulated lag, recent differences, seasonal
level and ramp contrasts. The prior-day contrast shifts **two** days at 24 h to avoid
the still-unobserved issue slot. Fixed constants scale inputs, not moments computed on
future data. The loss is absolute error on four lag-ramp residuals in 100 MW units.

- **N-HiTS-style**, adapted from [Challu et al.](https://arxiv.org/abs/2201.12886):
  two average-pooled MLP blocks at different rates. Subtract the interpolated backcast
  of the first block before the second. Add forecasts interpolated from 4 and 17 knots
  over slots 1–48; supervise only the four requested leads. This is not a validated
  continuous load curve.
- **PatchTST-style**, adapted from [Nie et al.](https://arxiv.org/abs/2211.14730):
  one univariate series, non-overlapping patches, learned positions, a two-head encoder
  and a shared lead-specific feature head. No masked pretraining. Changing the input,
  optimization and seeds together precludes attributing a difference to context length alone.

Optuna's seeded random sampler tries four configurations per architecture, each for three
epochs on a fixed random quarter from each respective train and validation period. Search
learning rate log-uniformly from 0.001 to 0.005, dropout 0 or 0.1, N-HiTS width 64 or 96
with initial pool 12 or 24, and PatchTST width 16 or 24 with patch length 24 or 48.
Select by minimum validation MAE across all four delays and leads. Refit from scratch
on the full training set with seeds 42, 314 and 2718, keeping the best of eight epochs
on full validation **per seed** and averaging all three predictions. Each epoch samples
one uniform delay per training origin. Batch 512, AdamW, gradient norm cap 1, CPU only.
This is a budgeted search; neither convergence nor optimal settings are established.

## Cost and reproduction

The selected configurations shared dropout 0.1 and learning rate 0.002910 (rounded).
N-HiTS used width 96 and pool 12; PatchTST used width 24 and patch length 24.
Times are sums across three full fits on three CPU threads, including validation but
excluding search, preprocessing and optimizer construction. Inference covers all four
scenarios in batches, not endpoint latency.

| Model | Parameters per member | Selected epochs | Fit (s) | Inference (s) |
|---|---:|---|---:|---:|
| N-HiTS | 60,049 | 7, 8, 8 | 28.21 | 1.76 |
| PatchTST | 19,329 | 8, 8, 8 | 75.06 | 2.55 |

Run in a separate Python 3.12 environment at the repository root:

```sh
python -m pip install -r requirements-v4-deep.txt
python -m src.models.v4_deep
python -m src.models.v4_deep_tree
python -m pytest -q tests/test_v4_deep.py tests/test_v4_deep_tree.py
```

The [run record](../reports/v4_deep.json) includes exact search parameters, MAE traces,
seed-level scores, versions and checksums. Library or CPU changes can alter optimization
and timings. The [compressed ledger](../reports/v4_deep_predictions.csv.gz) stores
six-decimal MW estimates keyed by issue, horizon and delay. Join to the
[original labels](../data/processed/forward_predictions.csv.gz) on `issue_utc` and
`horizon_hours`. The default dependencies can verify the ledger, selection trace,
information boundary and paired statistics without retraining. PyTorch is optional
for the gradient smoke test.
