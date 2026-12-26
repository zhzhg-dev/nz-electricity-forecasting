# When the UNI report is hours behind

A collector can fetch a fresh file containing old readings. This implementation
separates **availability**, **observation age** and **forecast quality**. It
does not reinterpret night-time holes as zero demand or create fake observations.

## Two ledgers, one receipt

The primary trial still rejects a tail over 12 half-hours, sends 8–12 to
review, and never counts either as eligible. Only after recording a
`stale_readings` or `long_delay` decision does the worker consider an
independent six-hour point and P05–P95 interval. It uses the *same*
[EMI Demand Trends](https://www.emi.ea.govt.nz/Wholesale/Reports/W_GD_C)
UNI half-hourly receipt. The long-gap estimate itself adds no HTTP calls,
GPU, external accounts or private uploads. Both EMI paths share one report.
The [optional Transpower study](grid_signal.md) requests a separate signal
only after these decisions and does not alter them.

The challenger runs only with an in-window receipt, a 4–18 h gap, at most
six interior holes and at least one of the four weekly references. It does
not run on a failed download. The gap is measured from the last observed
period **end** to the issue boundary, including the open period. Age at the
actual receipt is therefore usually about five minutes shorter.
The target is the **half-hour starting six hours after issue**, not a
six-hour average. Every estimate is tagged as research only. It cannot
rescue an official non-delivery or trigger a decision.

## Reproducible historical stress test

A separate CatBoost MAE model learns a residual on top of a weekly level
and ramp. Features include the last visible reading, seasonal changes,
recent variability, NZ calendar and holidays. At issue index i with d
missing periods, the newest permissible value is i−d−1. The previous
day's target is masked at d=36; no missing suffix is imputed. Unit tests
perturb the entire invisible suffix and compare full-history and live inputs.

- **Fit:** 2023–24 UNI snapshot; three sampled gaps per origin, 92,288 rows
  after filtering. Fixed seed 241226. Only numeric trees are shipped.
- **Calibration:** 1 January to 23 December 2025 inclusive (NZ time).
  Estimate signed residual quantiles in gap bands 8–12, 13–24 and 25–36
  slots. No neural extrapolation or retraining of the official model.
- **Replay:** January–November 2026, continuous time axis, last target ends
  by 1 December NZ midnight. The comparator is the median of available
  same-period readings 1–4 elapsed weeks earlier. Each row below uses the
  **same 16,020 issues**. Do not sum them as independent observations.
  The bands are paired model-minus-baseline MAE differences, resampling
  seven-day blocks of NZ issue dates (2,000 circular draws).

| Gap | Model MAE (MW) | Seasonal MAE (MW) | 95% paired range (MW) | P05–P95 coverage |
|---:|---:|---:|---:|---:|
| 4 h | 41.27 | 72.90 | −38.39 to −24.77 | 89.1% |
| 6 h | 41.76 | 72.90 | −37.91 to −24.31 | 88.8% |
| 9 h | 43.01 | 72.90 | −36.48 to −23.16 | 88.1% |
| 12 h | 43.50 | 72.90 | −36.03 to −22.74 | 87.6% |
| 15 h | 43.85 | 72.90 | −35.63 to −22.44 | 88.2% |
| 18 h | 47.11 | 72.90 | −31.82 to −19.48 | 85.5% |

[Full precision results](../reports/long_gap_replay.csv) ·
[model manifest](../models/v6_long_gap.json). These are historical snapshot
stress scenarios, not original publication vintages, independent experiments
or prospective service performance. They do not establish superiority over
an incumbent commercial forecast. The intervals under-cover at 18 h, and
real gaps depend on time of day. Keep the model out of primary decisions.

## When the download itself fails

The **recorded** challenger above still requires a successful in-window
receipt. A separate, on-demand **cached preview** is for operator diagnosis
only. It never creates a receipt, writes a forecast, retroactively fills
an outage, affects the sensor study or feeds delivery metrics. Do not use
it as a current reading or a high-load warning.

Run `python -m src.v6.outage` on the private trial host or refresh **Service**.
The latest attempt must have ended in a transient source failure at the
current or previous boundary. Recovery, a skipped boundary or the end of
the field period suppresses this view. At an exact boundary refresh again
after the clock advances. The preview uses the **next** boundary as the
reference and predicts the half-hour starting six hours after that, not
six hours from the last observed value. Example: a 00:15 check targets
06:30–07:00. The timestamp on a screen or export is a snapshot, not a live clock.

Require a verified full EMI receipt within 12 hours, at most six interior
holes, a 4–18 h gap at the reference and a weekly comparator. Only changes
received through the latest available receipt enter the model. The original
P05, median, P95 and four-week comparator are shown together. These intervals
were not calibrated specifically on network outages.

`python -m src.v6.outage_replay` asks a different question: at a historical
boundary with **no** report in the five-minute window, could the installed
model have estimated the +6 h target using the cache at the final failed
attempt? Count only transient source failures, not missed windows, schema
errors, late completions or retries that recovered. Reconstruct each input
at its own cutoff, and compare both point estimates to the same target
locked at target end plus seven days. Later revisions do not rescue a missing
or retracted label. Counts reconcile as failures = pending + mature,
mature = withheld + available, available = paired + missing label.
Errors and coverage are descriptive and conditional on the paired subset.
Adjacent half-hours can share the same outage. This replay is not an
independent test or a score for the stored challenger.

## Available inputs versus saved forecasts

Two local, read-only reports answer different questions. Neither contacts a
source, trains a model, backfills a forecast, or changes release eligibility.
Use the same absolute `--root` for both, or omit it for the local trial.
Omit `--as-of` for now. For a reproducible comparison use a timezone-aware
elapsed half-hour boundary no later than the source snapshot:

```powershell
python -m src.v6.route_audit --as-of 2026-12-26T21:30:00+13:00
python -m src.v6.gap_evidence --as-of 2026-12-26T21:30:00+13:00
```

**Input routes.** Each elapsed issue appears once, grouped by the NZ start
of the target six hours later. Local daylight-saving days need not contain
48 slots. The audit reads a temporary in-memory snapshot of the primary
ledger so the replay does not hold a file read lock throughout inference.

| Route | Interpretation |
|---|---|
| `eligible` | An eligible official profile exists. It takes precedence over retries. |
| `gap_supported` | With the report known at the stale or review decision, the installed gap model can reconstruct a point. This is **not** proof one was saved. |
| `outage_with_grid` / `outage_without_grid` | A transient failure with no in-window report, but sufficient cached history at failure. An enrolled signal received within the same window could have arrived **after** the failure. Absence does not imply a failed grid request. |
| `outage_unsupported` | A transient outage with no usable cache estimate. |
| `unattempted` / `other` | No completed attempt visible by the cutoff, or a different outcome such as a late failure or unsupported delay. |

The replay uses the installed weights identified by `replay_version`.
`shadow_plan_id` identifies the canonical plan fields, not the file checksum
used to authorise a handoff. Never add these counts to delivery.

**Saved forecasts.** Only rows written to the separate research ledger by
the cutoff and strictly before issue qualify. The audit checks plan, target,
timing, decision, receipt timestamp and source digest against the primary
ledger. It reads stored quantiles and seasonal points, not replayed ones.
Between boundaries, an already-saved estimate for the next issue can be
visible before that issue enters the route count.

- Within each version, `recorded = pending + paired + missing_locked_label`.
  The last value received from target end through target end + seven days
  wins, including a withdrawal. Later revisions cannot rescue missing labels.
  A next lock is a deadline, not a guarantee of a usable observation.
- Compare the stored median to the same four-week seasonal point on the
  same targets. A negative MAE difference favours the model. Report the
  slot-weighted difference, the average of daily differences with one vote
  per NZ target date, and the slot-weighted result after omitting each
  entire date. These are sensitivity checks, not independent trials or
  confidence intervals. Coverage and mean width refer to the same pairs.
- Inspect 06:00–11:59 first for the early-morning evidence gap, alongside
  all other time bands. No paired errors are shown until labels lock.
  Do not add dates across bands, pool model versions or claim improvement
  across all missed windows. A six-hour shadow point is not a 24-hour profile.

The private **Service** view shows the saved rows by target time. Download
trial status for the full `long_gap.evidence` breakdown. The public app has
no access to these ledgers.

## Private checks

From the project root with the same absolute `NZ_PILOT_DIR` as the
[V6 collector](v6.md#windows-recovery), or its default if unset:

```powershell
.\.venv\Scripts\python.exe -m src.v6.trial status
.\.venv\Scripts\python.exe -m src.v6.trial feed
.\.venv\Scripts\python.exe -m src.v6.gap_shadow
```

1. **Status** reports the official scores and a separate `long_gap` section.
   Its latest row is a historical record, not a perpetual current forecast.
   Only estimates stored before their deadline appear here. Results are
   grouped by model hash; labels lock seven days after the target ends.
2. **Feed** groups elapsed boundaries by NZ issue hour. Reading age uses
   the latest valid end at each scheduled receipt, including blocked ones.
   No receipt means no age. Each issue counts once regardless of retries;
   retries recovering a file are distinct from retries yielding an eligible
   forecast. The startup probe and outcome-only follow-up do not count.
3. **Offline replay** re-creates the reviewed or blocked inputs as they
   were received. It reads only the original pilot, never creates an
   estimate, and reports only mature pairs for errors. This estimates
   historical feasibility, not delivery. Do not combine it with live rows.

Future trial windows use `long-gap.sqlite3` alongside the private V6
ledger. It is append-only in the application and bound to the trial plan.
Keep it private. When moving to another machine, stop both writer and
watchdog first, transfer the file alongside the plan and activity log, and
back up the primary separately. The standard `.pilot.zip` excludes the
sidecar. Never copy the sidecar into another trial.

## Rebuild in a scratch checkout

With `requirements-v4.txt` installed, `python -m src.v6.long_gap_train`
replaces only this challenger's weights, manifest and replay CSV.
Run `python -m pytest -q tests/test_v6_long_gap.py tests/test_v6_gap_shadow.py tests/test_v6_feed_audit.py`
to check cutoff isolation, live/replay parity, interval ordering, test-set
metrics, retry accounting and late revisions. Serving uses the numeric
arrays only and does not import CatBoost.
