# Does a current grid signal help when the UNI report is late?

A private, optional six-hour comparison. Transpower measurements are **inputs**,
never replacements for the Electricity Authority's half-hour UNI demand label.
No registration, new package, hosted database or GPU is needed for this path.
The public portfolio does not fetch the grid page or expose the local results.
The [closing half-hour study](nowcast.md) reuses these same receptions,
with a different target and label lock. Its nested estimates do not change
the direct six-hour comparison below.

## Source and boundaries

[Operational-zone load](https://www.transpower.co.nz/system-operator/live-system-and-market-data/load-operational-zone)
shows system-operator snapshots. [Live load data](https://www.transpower.co.nz/system-operator/live-system-and-market-data/live-load-data)
describes the indicative feed. Northland (GZ1) and Auckland (GZ2) are
separate signals; their sum is not assumed to equal UNI. Availability is
best-effort. A numeric observation is not evidence of a forecast gain.

The reader checks 14 zone identifiers, the two relevant names, column order,
timestamp and rounded totals. It interprets the timestamp in Pacific/Auckland,
rejects ambiguous and nonexistent local times, future readings, or observations
older than 15 minutes **when received**. No stale carry-forward. For each
zone the only retained predictors are:

- arithmetic mean of the seven MW snapshots from 0 to 30 minutes ago;
- latest minus oldest snapshot, in MW.

These are not interval energy or settlement measurements. The local sidecar
holds derived features, a digest of the response, UTC observation and receipt
times, and research metadata. It does not archive the page. Keep the file,
status export and all trial data private. Review
[Transpower's terms](https://www.transpower.co.nz/terms-and-conditions)
before any reuse or redistribution. Tests use invented data.

## Prospective comparison

1. In each enabled field window, let the primary collector and the existing
   [long-gap model](long_gap.md) go first. With at least 25 seconds remaining,
   make at most one grid request. The collector waits at most 18 seconds for
   the download thread. A late answer cannot write to a ledger. A still-busy
   thread prevents another fetch. Follow-up slots do not request grid data.
2. Save the sensor outcome separately, including failed and unmatched cases.
   Only match a long-gap P50 stored for the same plan and issue before grid
   receipt. Never rebuild the original forecast from revised data. Skip
   missed windows and stop when paused. A connectivity probe earns zero credit.
3. Let t be a prior issue. For each current fit, admit only rows from the
   same long-gap version whose target interval [t+6h, t+6h30) ended at
   least seven days before the current receipt. Use the latest EMI value
   actually received by **that label's own deadline**, including a null
   retraction. Start predictions only after 96 valid pairs spanning at least
   seven NZ issue dates. These are operational warm-up limits, not power
   calculations. The warm-up itself takes more than a week.
4. On exactly those paired training rows, fit two ridge regressions to
   actual minus long-gap P50. Both use training-only standardisation, an
   unpenalised intercept, fixed alpha 24, P50, tail length, cyclic target
   time and target weekend. Only the augmented regression adds the four
   sensor features. Each model predicts a nonnegative point in MW. The
   ledger binds both outputs to their training-input hash before issue.
5. Evaluate unchanged predictions on common locked outcomes only. Report
   MAE for the original P50, control and augmented estimates, plus the
   paired augmented-minus-control difference in MW. Negative favours the
   sensor. Report the sample count **and** number of NZ dates; adjacent
   half-hours are correlated. The comparison is conditional on successful
   matches. It does not imply gains for missing windows or authorize promotion.

## Run on one host

Use the existing trial root or set the same absolute `NZ_PILOT_DIR` for
every command. After a code upgrade, [restart the worker](v6.md#windows-recovery)
once. No scheduled request is made unless enabled for this specific plan.

```powershell
.\.venv\Scripts\python.exe -m src.v6.grid_signal probe
.\.venv\Scripts\python.exe -m src.v6.grid_signal enable
.\.venv\Scripts\python.exe -m src.v6.grid_signal status
.\.venv\Scripts\python.exe -m src.v6.grid_signal disable
```

The standalone probe does not write anything. Enabling validates connectivity
once and stores a separate activation receipt. The first full five-minute
window after enabling is eligible. Disabling leaves history in place and
does not stop EMI. In the status report, `scheduled` counts elapsed issue
boundaries; `windows` includes attempts already recorded ahead of issue.
`matched` means same-issue inputs, not mature pairs or predicted improvements.
The private Service view shows the last match and scoring progress.

`grid-signal.sqlite3` is a private append-only companion, outside the
primary backup ZIP. For a move, pause the trial, wait for both locks to
clear and copy it with the matching plan and long-gap ledger. Never run
two hosts for one plan or mix companion files from different trials.

Offline tests: `python -m pytest -q tests/test_v6_transpower.py tests/test_v6_grid_model.py tests/test_v6_grid_signal.py`.
