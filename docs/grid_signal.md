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

## Same-window evidence

On a configured private host, use **Service → When can the signal be tested?**
or run `python -m src.v6.grid_signal evidence`. The report is read-only: no
network calls, training, reconstructed forecasts or changes to the trial.
The JSON download contains aggregate diagnostics, not raw load features.
Keep it private. The connection probe and periods without an observation
attempt are not candidates; see `status` for scheduled and missed windows.

**Two clocks.** At a 12:00 issue, the closing target ends at 12:00, while
the direct six-hour target ends at 18:30. Each label freezes seven days
after its own end. A missing value or retraction at the lock excludes it;
a late revision cannot fix it. Each version has its own pair and NZ date
counts. The earliest training date is an optimistic bound based **only**
on already recorded cases, assuming every pending label arrives. A blank
bound means even these cases cannot meet both requirements. A lock is not
a scheduled refit. The next qualifying receipt triggers the actual fit.

**Fixed comparison.** Keep both original prospective evaluations. In
addition, compare the two six-hour strategies only on their intersection:

| Stored point for the same target | Without the grid signal | With the grid signal |
|---|---|---|
| Direct residual correction | Direct control | Direct sensor |
| Correction [via the closing estimate](nowcast.md) | Transfer control | Transfer sensor |

The fifth point is the original long-gap P50. Each strategy fits both
arms on its own identical historical rows. Training sets may differ **between**
strategies. Compare sensor MAE minus control MAE within each strategy.
Transfer sensor minus direct sensor compares whole systems, not the effect
of a single feature. Negative differences favour the first named estimate.
All five points must have been saved before the same issue, with the same
original P50, gap, target and locked UNI outcome. Do not require a realized
closing label to score the future half-hour. Version combinations never pool.

**Denominators and interpretation.** Each completed grid record is counted
once. The first applicable exclusion is source failure, no long-gap match,
failed direct fit, missing closing estimate, then warm-up. Common predictions
are pending, missing at lock or paired. Report changes per slot and also
average the within-date changes equally across NZ issue dates. Recompute
the slot-weighted difference leaving out each whole date, reporting the
range only with two or more dates. This is a sensitivity check, not a
confidence interval. Adjacent slots are correlated; even adjacent dates
may share conditions. No randomized treatment, significance test, early
stopping, tuning on interim scores or automatic release. The comparison is
descriptive and limited to common windows, not all demand periods.

The [100-window offline rehearsal](../tests/test_v6_sensor_rehearsal.py)
uses synthetic inputs and temporary databases. It exercises the actual
prediction path and two lock times, not live model performance.

## Outage-only transfer

**Question:** When an EMI request fails but the current grid observation
arrives, does transferring its closing-interval correction reduce +6 h
absolute error relative to the same correction without grid inputs?
This is a private prospective comparison, not a replacement data feed.
No new request, installation or enable switch is needed on a host that
already collects grid signals. Restart the worker once on upgrade.

1. After the primary retry loop, require this window's final transient EMI
   failure, no in-window receipt and a fresh, unmatched grid observation.
   A probe, collector miss, recovered retry, stale but successful report
   or a previous window's failure cannot qualify. Only attempt the extra
   computation with more than five seconds left. The original deadline,
   stop flag, unique issue and opt-in checks still apply.
2. At the grid receipt cutoff, require the same verified history as the
   [cached preview](long_gap.md#when-the-download-itself-fails). Compare
   the exact input digest, reading end and gap to the closing model.
   Store a **separate** nested `outage_6h` record in the immutable grid
   row. The top-level observation remains unmatched. The on-demand preview
   and retrospective replay still write nothing. Earlier outages are not
   reconstructed. No changes to the primary ledger, existing training
   examples, direct or transfer match counts, or official scores.
3. During warm-up save only the cached baseline and seasonal comparator.
   After the closing model qualifies (96 locked pairs, seven NZ issue
   dates), reuse its fitted control and sensor estimates. For each, apply
   [the same frozen gain and clipping](nowcast.md) to the difference from
   its closing prior, then add the result to the same cached +6 h P50.
   The two points share the fitting fingerprint. No additional model
   is trained on this selected outage subset.
4. Run `python -m src.v6.grid_signal outages` on the private host.
   Count elapsed records only, including withheld reasons where captured.
   Records without an outage attempt (before upgrade, unavailable sensor
   or too little time) are **not** part of that count. For all failed
   windows use the [primary feed audit](v6.md#two-clocks-for-coverage).
   Each saved baseline is pending, missing at lock, or paired. Only the
   subset with both saved corrections and a locked label enters the
   sensor comparison. A later revision cannot repair a null at D+7.
5. Report sensor minus control MAE on those same intervals, grouped by
   model versions and NZ **target** time, including 06:00–11:59. Negative
   favours the sensor. Weight slots equally, also show equal-date changes
   and sensitivity to omitting each whole target date. Both methods see
   the same case concurrently; there is no randomized assignment, claim
   of independence across slots or causal interpretation. Similar weather
   and one outage can span days. No automatic promotion.

The [offline rehearsal](../tests/test_v6_outage_sensor_rehearsal.py) uses
invented observations, tests both real fits and an exact label deadline,
and is not evidence of a real improvement.

## Run on one host

Use the existing trial root or set the same absolute `NZ_PILOT_DIR` for
every command. After a code upgrade, [restart the worker](v6.md#windows-recovery)
once. No scheduled request is made unless enabled for this specific plan.

```powershell
.\.venv\Scripts\python.exe -m src.v6.grid_signal probe
.\.venv\Scripts\python.exe -m src.v6.grid_signal enable
.\.venv\Scripts\python.exe -m src.v6.grid_signal status
.\.venv\Scripts\python.exe -m src.v6.grid_signal evidence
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

If a direct fit fails, the receipt and any usable closing estimate survive;
the failed direct fit contributes neither a direct training case nor a
forecast. A stalled download cannot write after its deadline. With the
trial watchdog active, a persisted failure and still-busy sensor thread
allow a process restart before the next window. A standalone collector
continues to prioritise EMI. A mismatched grid record or original long-gap
match fails verification instead of silently joining different histories.

Offline tests: `python -m pytest -q tests -k "v6_transpower or v6_grid or v6_sensor_rehearsal"`.

Design reference: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner,
A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge
for Research Agents](https://doi.org/10.48550/arXiv.2609.00065).
