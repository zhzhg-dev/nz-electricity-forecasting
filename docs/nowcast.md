# Can a current load estimate improve the next six hours?

[Interactive stress test](https://nz-electricity-forecasting.streamlit.app/?view=service)
· [All scenarios](../reports/nowcast_sensitivity.csv)
· [Sensor collection](grid_signal.md)

**Result so far:** a history-only estimate of the closing half-hour beats
the four-week median in the six historical delay scenarios. A biased signal
can make the six-hour forecast worse. There is **no measured Transpower
accuracy gain yet**. The new comparison runs privately alongside the existing
direct six-hour ridge study. Neither is a fallback for official delivery.

## Two different targets

At a 12:00 NZ issue, use the inputs received before 12:00 to estimate
the mean UNI load over 11:30–12:00. Separately, the existing long-gap model
predicts 18:00–18:30. The corresponding labels lock seven days after
12:00 and 18:30, respectively. Use the last EMI revision actually received
by each lock, including a retraction. A missing label stays missing.

The current model is a 360-tree CatBoost MAE fit to residuals from a weekly
level and ramp, with recent variation, weekday, holidays, clock and lagged
loads. For issue i and d missing slots, the target is i−1 and the last
visible slot i−d−1. Shifting the origin and tail together keeps that cutoff
unchanged. No inferred load is added to the observation history. The live
path uses the historical vintage available at grid receipt, including holes.

## Historical stress test, not a sensor backtest

Train on 2023–24 EMI snapshots, three sampled gaps per origin, seed
241228 (92,255 training examples, not independent observations). Calibrate
the six-hour transfer on 2025 data through 23 December. A pre-existing
[long-gap P50](long_gap.md) provides the unchanged six-hour reference.
For each gap band, let z be final current load minus the history-only
estimate, and e be final six-hour load minus that P50. Fit a zero-intercept
slope: sum(z × e) / (sum(z²) + n × 50²), bounded to [0, 0.5].
The 50 MW assumption is a fixed noise stress, not a sensor specification.
The three gains are 0.127 (8–12 slots), 0.170 (13–24), and 0.180 (25–36).
Multiply the gain by the estimated innovation clipped to ±150 MW;
add it to P50, flooring the resulting point at zero. No uncertainty
interval is claimed for this adjusted point.

On 16,020 common issues per gap from January–November 2026, replace the
unknown signal with the final current UNI value plus artificial error.
This uses an unavailable future value by design. It never enters a live
fit. The ideal case is a reference scenario, not a performance guarantee.
Zero-mean Gaussian errors use one fixed draw per issue (seed 241227)
scaled to the stated standard deviation across all gaps. The bias scenario
adds exactly 100 MW with no random error.

| Gap | Current MAE | Original +6 h | Ideal | σ 50 | σ 100 | +100 bias | Paired change at σ 50 (95% range) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 h | 37.33 | 41.27 | 40.29 | 40.60 | 41.38 | 42.68 | −0.68 [−0.91, −0.46] |
| 6 h | 40.56 | 41.76 | 40.44 | 40.77 | 41.59 | 42.83 | −0.98 [−1.29, −0.70] |
| 9 h | 42.90 | 43.01 | 41.08 | 41.72 | 43.11 | 44.75 | −1.29 [−1.77, −0.83] |
| 12 h | 44.05 | 43.50 | 41.31 | 41.91 | 43.28 | 45.03 | −1.59 [−2.07, −1.14] |
| 15 h | 45.74 | 43.85 | 41.45 | 42.10 | 43.58 | 45.64 | −1.75 [−2.29, −1.23] |
| 18 h | 46.67 | 47.11 | 44.59 | 45.24 | 46.68 | 48.53 | −1.87 [−2.51, −1.26] |

All errors in MW. The current four-week comparator is 72.99 MW MAE.
Other than the current column, all estimates target the same +6 h interval.
Negative paired differences favour adjustment. Resample seven-day circular
blocks of NZ issue dates, 2,000 draws (seed 20261214), conditional on
this noise realisation. The six rows reuse the same dates. This is a
sensitivity study on previously examined snapshots, not a blind test.

## Prospective sensor comparison

Use only newly stored, valid grid receptions in enabled windows with a
usable EMI history (1–36 missing trailing slots, at most six internal holes).
No new HTTP calls, no extra database and no rebuilding old predictions.
A grid failure, insufficient time or inadequate history earns no estimate.
Before a sensor fit is possible, retain the history-only estimate and
four-week reference. No conversion of GZ1 + GZ2 into measured UNI.

1. Admit only previous nowcast records from the same version whose current
   label has locked by the new cutoff. Require 96 pairs and seven distinct
   NZ issue dates. This is an engineering minimum, not a power calculation.
2. Fit two residual ridge models (alpha 24, intercept unpenalised,
   training-only scaling) on exactly these rows. Both use history-only
   MW, tail, cyclic local time and weekend. Only the sensor arm adds two
   regional means, two changes and the time from observation to issue.
3. Store both points and a training digest before issue. Where an existing
   same-window long-gap P50 exists, propagate **both** points separately
   with the same clipped transfer above. The original P50 never changes.
4. Primary comparison: corrected sensor minus corrected control **current**
   MAE. Secondary: sensor minus control **six-hour** MAE. Report original
   errors on the same pairs and the number of NZ dates, grouped by model
   versions. Missing observations are not independent failures of either
   arm. No significance test, automatic promotion or generalisation to
   missed windows. The existing direct +6 h experiment stays separate.

## Replay actual report vintages

On the private host, run `python -m src.v6.now_audit` or choose **Service →
Replay locked outcomes**. The reader snapshots the ledger and releases
SQLite before inference. It cannot issue forecasts, change the plan or
add trial credit. Keep the aggregate JSON private.

For each elapsed boundary, the last completed attempt must have a receipt
in its five-minute window, after any previous attempt and no later than
completion. A failed, missing or late attempt is not a prediction. Rebuild
history using changes through that receipt only, including null revisions,
and mask the closing half-hour. A delivery block need not exclude a case
from this separate history-only study. Apply the gap, history and seasonal
availability checks before scoring.

Compare the **currently installed** nowcast with its four-week median on
identical pairs. The target is the closing half-hour, locked at issue + 7
days; a retraction at lock leaves no label. `mature` counts elapsed locks,
`eligible` includes missing labels and `paired` counts scored cases only.
Negative paired MAE differences favour the nowcast. Check paired dates,
gap bands (half-hour counts), attempt states and exclusions before reading
the average. This is retrospective, not evidence of prospective delivery,
sensor performance or the six-hour effect in the simulation.

## Reproduce

With `requirements-v4.txt` installed, from the project root:

```sh
python -m src.v6.now_train
python -m src.v6.now_replay
python -m pytest -q tests/test_v6_now_live.py tests/test_v6_now_score.py tests/test_v6_now_replay.py tests/test_v6_now_audit.py
```

The first command rebuilds the numeric model and manifest. The second uses
the released models without training. Restart a local worker between windows
only after verifying the artifacts. On a private host with the [grid study
enabled](grid_signal.md), open **Service** or use
`python -m src.v6.grid_signal status`. Keep those outputs private.

Design reference: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner,
A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge
for Research Agents](https://doi.org/10.48550/arXiv.2609.00065).
