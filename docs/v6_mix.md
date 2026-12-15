# Can a dynamic mix improve high-load warnings?

**Keep the weather specialist as the research reference.** The dynamic model
changed 20 of 16,008 half-hour decisions but none of the decisions at the
141 starts of high-load episodes. It missed one fewer high period and caused
three additional false warnings. Its probability error was slightly higher.
There is no demonstrated benefit sufficient to replace the reference or
promote either policy to live use.

[Scored decisions](../reports/v6_mix_predictions.csv.gz) ·
[Comparison](../reports/v6_mix.csv) · [Reliability](../reports/v6_mix_reliability.csv) ·
[Protocol and digests](../reports/v6_mix_run.json)

## Question and operating point

For Upper North Island (UNI) demand ≥1,836 MW, compare a single online
weighting rule with the [archived temperature specialist](v5_weather.md)
assuming weather is available eight hours after initialization. The primary
outcome is paired Brier score (mean squared probability error, lower is
better). Test the same half-hours at a six-hour lead with five missing
trailing periods (150 minutes including the still-open period). We retain
one prediction per target, not one replicate per model.

For a secondary decision audit, warn if probability ≥20%. Charge four
illustrative units per missed high **half-hour**, one per false half-hour
warning. The cutoff matches that 4:1 assumption for well-calibrated
probabilities. It was not optimized on the replay. These costs do not price
an entire episode, the duration of an intervention or actual financial
outcomes. Independently count successful warnings at the **first** high
half-hour after a below-threshold measurement, not later chances to catch it.

### January–November 2026, New Zealand target time

| Predictor | Brier ↓ | Alerts | False | Missed periods | Starts caught | 4:1 loss ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Weather +8 h | 0.013441 | 1,151 | 376 | 63 | 121/141 | 628 |
| V4 | 0.016081 | 1,206 | 458 | 90 | 117/141 | 818 |
| V5 profile | 0.016579 | 1,223 | 460 | 75 | 117/141 | 760 |
| Equal mix | 0.014457 | 1,197 | 426 | 67 | 118/141 | 694 |
| Dynamic mix | 0.013506 | 1,155 | 379 | 62 | 121/141 | 627 |

The dynamic-minus-weather difference was **+0.000065** in Brier score
(paired 95% block range −0.000036 to +0.000181), and **−0.062** loss
units per 1,000 periods (−0.813 to +0.625). Neither interval excludes zero.
The single unit of lower aggregate loss would vanish if a miss cost only
three times a false alert. The blend typically put over 93% of winter
weight on weather, so these two predictors were nearly the same.

**Winter (June–August)** is a nested diagnostic, not an independent trial.
799 of the 838 high-load periods occurred in winter. On its 4,416 targets
both approaches caught 105 of 121 starts and had 290 false periods.
Dynamic missed 55 high periods vs 56 for weather. Brier difference +0.000034
(−0.000240 to +0.000330); loss difference −0.906 per 1,000
(−3.170 to +1.132). See the full table for all five methods.

## How scores become weights

1. Align V4 and weather risks in the V5 weather archive with the
   [V5 profile](v5_product.md) ledger. Match UTC issues, targets and actual
   MW against checked snapshots. The inherited January–October and November
   studies each omit the first six hours of targets in their local window.
   Use the full measured half-hour immediately before each target to label
   starts, including across gaps. That information never triggers an alert.
2. Freeze one weight vector per Auckland **issue** date at local midnight
   minus five minutes. Use only previous errors whose target end plus seven
   elapsed days lies in the preceding 60 elapsed days, open on the left and
   closed on the right. Keep prior weights within the day, even over
   daylight-saving changes. No 2025 warm start.
3. For each expert, sum the eligible squared probability errors. Compute
   softmax of −2 times these cumulative losses; give this distribution 90%
   of the weight and a uniform distribution the remaining 10%. Without
   labels all three experts get 1/3. Weighted probabilities are convex
   combinations, not votes. No future labels, warning budget or event-count
   constraint sets the daily weights. No tuning sweep was performed.
4. Calculate paired deltas against weather on **identical** targets.
   Resample the per-target differences in 2,000 bootstrap draws of seven-day
   circular NZ calendar blocks (seed 20261214), retaining slot weights.
   These percentile ranges describe this replay, not between-year model
   variability or causal effects. Fixed probability deciles in the
   reliability file are left-inclusive; 100% belongs in the final bin.
   Empty bins have no observed rate.

This is a historical simulation using previously inspected periods,
archived expert predictions and revised observations. The D+7 restriction
controls feedback timing for the mix; it cannot recreate original receipt
times, remove training assumptions of the individual experts, or guarantee
that the weather inputs were available live. The comparison is not an
industry benchmark. The V5 service and model promotion policy are unchanged.

## Reproduce offline

From the repository root in the Python 3.12 environment:

```sh
python -m src.v6.mix
python -m pytest -q tests/test_v6_mix.py
```

The run regenerates the four files linked above from the checked-in inputs.
Read probabilities with `float_precision="round_trip"` in pandas.
Tests include poisoning labels before maturity, replacing future expert
risks, checking daily weights against a separate batch calculation,
and reconciling warning counts, costs and reliability. See the
[software-methods acknowledgment](v5_product.md#reproduce-the-profile).
