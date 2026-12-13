# If each model could send the same number of alerts

The [original OTA2201 benchmark](prss_benchmark.md) applied March cutoffs to
April 2026. Official PRSS and logistic regression sent two alerts each, while
boosting sent 27. Comparing early warnings alone therefore mixes ranking
performance with the number of opportunities to warn. This audit keeps those
original results intact and asks a separate question: which events were near
the very top of each model's April ranking?

**This is a retrospective diagnostic, not a deployable alert rule.** Identifying
the top scores for the whole month requires future scores. We compare both
observed volumes (2 and 27) and 12, equivalent to four weeks at three alerts
per week. These are exploratory cut points, not validation-selected thresholds.

| Alerts per model | Official PRSS | Logistic regression | Boosted trees |
|---:|---:|---:|---:|
| 2 | 0 early, 0 false | 0 early, 0 false | 0 early, 0 false |
| 12 | 1 early, 0 false | 1 early, 0 false | 4 early, 2 false |
| 27 | 1 early, 0 false | 1 early, 0 false | 6 early, 2 false |

“Early” counts distinct events warned before onset, out of **101 verifiable
onsets**. “False” counts alerts for periods at or below the training threshold
of NZ$95.89/MWh. Those counts do not add up to the budget: a correct period
alert can arrive after an event starts or duplicate an earlier warning.
At 27 alerts, official PRSS marked 27 positive periods but warned only one
known onset in advance. Boosting marked 25 positive periods and warned six
onsets, at the cost of two false alerts. It still missed 95 of 101 onsets.
Neither this small comparison nor a single node-month establishes a superior
policy; the original official score still has the best average precision.

## What counts

- The same 1,440 issue/target pairs are used throughout. April has 1,442
  half-hours in New Zealand because the clocks go back. The first two targets
  require a March issue and are excluded. All runs pass the original assumed
  10-minute publication delay. The original label is positive in 834 slots
  (57.9%); it does not identify rare extremes during this month.
- Each model ranks scores from highest to lowest, with the earlier issue first
  on an exact tie. None of the nine rankings split a tie at the cutoff.
- The first eligible target, 1 April at 01:00 NZDT, is already above threshold.
  Its preceding target is outside this saved test grid, so the start of this
  first stretch is unknown. Keep those slots for period scoring, but exclude
  that stretch from onset scoring. This explains the difference from the
  original 102 observed stretches. For later stretches of consecutive positive
  half-hours, an alert must target the stretch and be issued strictly before
  its first target. Multiple alerts for one event count once, at the earliest
  qualifying issue. Median lead refers only to events warned in advance.

## Reproduce offline

The [scored snapshot](../data/snapshots/prss_april_2026.csv.gz) is the unchanged
`predictions.csv.gz` from [the original run](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/runs/46333072705).
The command checks the file digest, April grid, issue/arrival timing, frozen
alerts, event metrics and average precision against the [original scores](../reports/prss_2026_april.json)
before producing the [full audit report](../reports/alert_audit.json).

```bash
python -m src.models.alert_audit
python -m pytest -q tests/test_alert_audit.py
```
