# What improved, and what did not?

**One-hour demand error fell 6.2% against the original tree in November.**
The more important change for uncertainty was recalibrating from recent
completed errors, not fitting a neural network. This is a historical backtest,
not a live service.

## Audit of the previous release

The [reconciliation test](../tests/test_published_replay.py) checks all 93,554
v2 predictions against timestamp lookups in the pinned EMI history, including
the fallback ramp, split boundaries and published scores. The v2 median beat
the four-week ramp in all 40 month-by-lead cells from January through October
2026. But one-hour interval coverage fell below the 90% target every month:
89.2% in January, 71.4% in April and 71.9% in October. The old aggregate
81.2% obscured that variation. These are correlated observations, not 40
independent replications.

The earlier regional MLP study used development folds and different input
features. We could not conclude it would win on a later period. In the price
study, the two methods sent different numbers of alerts. The separate
[price audit](alert_audit.md) holds counts fixed and removes an unobservable
event start from the denominator.

## What was tested

The [protocol](forward_protocol.md) and [model implementation](../src/models/forward.py)
were committed locally before retrieving the [November EMI snapshot](../data/snapshots/uni_demand_2026_nov.csv.manifest.json)
(commits `3254ae7` and `537050e`). January–October 2026 had already been
inspected; treat it as retrospective. The new test window is 1–30 November
2026, in Auckland time. Both the issue and target interval must fit within
each window, hence 1,438 one-hour cases from 1,440 half-hours.

The [three-seed residual network](neural_challenger.md) learns how much to
correct the four-week ramp at four leads jointly. Training stops at the end
of 2024. A July–November 2025 MAE grid search selected neural weights of
90%, 90%, 85% and 65%, respectively. The remaining weight goes to the frozen
v2 tree median. Neither the network, tree nor blend weights update on test data.

For each issue time, use the preceding 28 elapsed days of completed errors
to scale a symmetric interval using the tree's local width. The tree-only
rolling control keeps exactly the same point forecasts as v2. It changes
both the band shape and calibration procedure; it does not isolate symmetry
from window length. This is empirical rolling calibration, not a formal
guarantee under drift or an implementation of EnbPI or ACI.

## Demand results

MAE in MW. Delta = blend minus tree. Brackets give 95% percentile bounds from
2,000 paired circular seven-day block resamples, retaining NZ days and slot
weights. A single month supplies only around four non-overlapping weeks.

| Period | Lead | Ramp | Tree | Neural | Blend | Delta [bounds] |
|---|---:|---:|---:|---:|---:|---:|
| Jan–Oct | 30 min | 25.98 | 22.57 | 19.03 | 18.97 | −3.61 [−4.28, −2.98] |
| Jan–Oct | 1 h | 33.41 | 27.85 | 23.27 | 23.14 | −4.71 [−5.56, −3.89] |
| Jan–Oct | 6 h | 67.36 | 43.93 | 39.23 | 38.51 | −5.42 [−6.79, −4.04] |
| Jan–Oct | 24 h | 60.45 | 48.34 | 43.97 | 43.88 | −4.46 [−5.62, −3.35] |
| November | 30 min | 26.23 | 25.73 | 24.16 | 24.04 | −1.69 [−2.20, −1.19] |
| November | 1 h | 30.12 | 28.73 | 27.19 | 26.94 | −1.79 [−2.32, −1.20] |
| November | 6 h | 45.01 | 31.10 | 31.29 | 30.46 | −0.64 [−1.78, +0.43] |
| November | 24 h | 41.24 | 32.36 | 31.05 | 30.29 | −2.08 [−3.51, −0.24] |

At 1 h the blend beat the tree on 23 of 30 local days, but only cut MAE by
0.25 MW relative to the neural model alone. At 6 h the paired bounds span
zero; the point estimate alone is weak evidence of a stable improvement.

| One-hour band, November | Coverage | Width (MW) | Interval score ↓ |
|---|---:|---:|---:|
| Frozen tree | 70.7% | 80.13 | 201.01 |
| Same tree + rolling | 89.8% | 132.44 | 170.30 |
| Blend + rolling | 89.4% | 121.07 | 163.88 |

The 90% interval score equals width plus 20 times the distance outside the
band. The blend improves that score even after paying the width penalty.
Maximum observed November demand was 1,660 MW; the training 95th percentile
was 1,836 MW. No high-load coverage estimate exists for that month.

## Reproduce and extend

Run `python -m src.pipeline forward` from the repository root using the pinned
dependencies. It verifies all three demand snapshots, retrains on CPU and saves
[paired forecasts](../data/processed/forward_predictions.csv.gz), [aggregate
metrics](../reports/forward_metrics.csv) and [target-month slices](../reports/forward_monthly.csv).
To reconstruct the first bands, regenerate the unscored December 2025 warm-up
and boundary forecasts from source. October issues for November targets are
excluded from both score windows but their errors can enter calibration **after**
the targets end. The original v2 New Year purge remains in the history.
Rounding and platform-specific numerical libraries can affect the last digits.

Next validation: retain first-published market readings with actual arrival
and revision timestamps, replay under realistic lags, and run through a full
winter without reselecting weights. For prices, validate sequential alert
budgets across several nodes and seasons before operational use. For weather,
the eight December forecast initializations remain too few to justify including
temperature in the default model.

## Method and software notes

- [Xu & Xie (ICML 2021)](https://proceedings.mlr.press/v139/xu21h.html) and
  [Gibbs & Candès (NeurIPS 2021)](https://papers.nips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html)
  motivate treating sequential coverage under drift as a separate problem.
- Review and design guidance: Kassis, T., Agarwal, V., He, Y., Patel, D., &
  Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural
  Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065).
  This is a workflow reference, not independent evidence for these forecasts.
