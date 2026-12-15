# What does an extra winter warning buy?

At **6 hours ahead, with the newest 150 minutes of demand hidden**, lowering
the V4 probability cutoff from 50% to 20% caught 27 more high-load starts.
It also produced 230 additional false half-hour alerts. With prompt inputs,
the case for changing the existing policy is much weaker.

This is a **retrospective decision audit**, not an operational warning
service. The cutoff rules were fixed for this audit, not optimized on winter
labels. The 2026 winter has already been studied. Nothing here promotes V4.

## Same 4,416 targets, four rules

Every row below uses the same 6-hour / 150-minute scenario. UNI demand
reached **1,836 MW** in 799 half-hours, forming **121 starts**. FP and FN
count false and missed **periods**. The starts columns count first targets
of distinct high-load runs, not the total time above threshold.

| Rule | Alerts | Precision | FP | FN | Starts caught / missed | Cost 1:1 | Cost 4:1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current point ≥1,836 MW | 642 | 70.4% | 190 | 347 | 49 / 72 | 537 | 1,578 |
| V4 median ≥1,836 MW | 778 | 81.4% | 145 | 166 | 77 / 44 | 311 | 809 |
| V4 risk ≥50% | 733 | 83.8% | 119 | 185 | 75 / 46 | 304 | 859 |
| V4 risk ≥20% | 1,067 | 67.3% | 349 | 81 | 102 / 19 | 430 | 673 |

The extra 334 alerts between 20% and 50% included 104 true highs. Average
forecast probability in that band was 32.8%; the observed fraction was
31.1%. The looser rule improved first-target coverage but not exact timing:
requiring a **new** alert to switch on at the exact start gives 24, 50, 47
and 42 matches respectively. An alarm already on before the true start can
cover the first target without identifying the transition.

## How to read loss

One false-positive period costs one unit. A missed high period costs either
one or four units: `FP + r × FN`. With a calibrated probability, a single
period, and no other costs, alerting breaks even at `1 / (1 + r)`. That
gives the two fixed risk cutoffs; ties trigger. The same two loss functions
are applied to all four rules. These are illustrative costs, not NZ dollars
or estimates of grid harm, and they price neither distinct events nor alarm
fatigue. No future ranks, realized event budget or onset labels inform alerts.

At 4:1 in the delayed example, the 20% rule incurred **42.6%** of current
loss. The paired change was −204.9 units per 1,000 targets (descriptive
95% block range −291.9 to −116.2). For the **same six-hour lead with no
missing tail**, costs were 621 versus 622, a change of −0.2 per 1,000
(−23.3 to +23.8). At equal costs with prompt inputs, the current point
rule cost 250, below all three V4 alternatives (282, 312, 402).
The comparator switches from the blend to a seasonal fallback when a
tail slot is hidden; the delayed result is not a gain over the prompt blend.

## Scope and checks

- Target starts span 1 June through 31 August 2026 in Auckland time.
  Each forecast precedes its exact target by 0.5, 1, 6 or 24 hours. May
  issues are retained. One 31 May target supplies prior state only, so a
  run crossing midnight is not counted as a new onset. An alert for the
  second slot of a run cannot rescue a missed first slot.
- The [full scores](../reports/v4_events.csv) cross those leads with 0–7
  missing trailing half-hours. `ratio_r` divides each rule's cost by the
  current rule's in the same cell. `delta_r_lo/hi` use 2,000 paired
  circular seven-day resamples of NZ target days. These describe one
  winter, not independent wins across 32 cells or simultaneous intervals.
- [Reliability bands](../reports/v4_events_reliability.csv) compare mean
  risk with observed frequency. The probability calibration used July–
  November 2025. The December 2025 NZ summer calibration adjusted outer
  demand intervals, **not** the risk classifier. Neither guarantees winter
  transfer: at 24 hours / 210 minutes the ≥50% band averaged 79.6% risk
  versus 76.2% observed. Check new seasons and real arrival delays
  [prospectively](PRODUCTION_MONITORING.md).

Run from the repository root with the published predictions and study
manifest. The script verifies the prediction digest, threshold, exact
clocks, complete grids and matching observations before scoring.

```sh
python -m src.v4.events
python -m pytest -q tests/test_v4_events.py
```
