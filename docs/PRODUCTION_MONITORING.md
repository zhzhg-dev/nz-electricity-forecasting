# Prospective UNI shadow evaluation

**What was served, and would a different model have improved it with the
same delayed readings?** Only the first question is answered at issue time.
The second requires paired forecasts and labels observed seven days after
each target ends. Historical replay, manual API calls and synthetic tests
never supply missing prospective issues.

The V1 point policy remains in control: blend for a present last slot,
seasonal fallback for a missing one, no issue for an unusable history.
The V4 challenger has a separate model pointer and may propose seven
quantiles and a high-load probability. Nothing here promotes V4 or changes
the served value. See [V1 service and data limitations](operations.md).

## Start an isolated stack

From the repository root, with Docker Compose. Use the same project name
and both files throughout. This keeps the image tag and named volumes
separate from a normal V1 deployment. Port 8000 on localhost must be free.

```sh
docker compose -p nz-uni-shadow -f compose.yaml -f compose.shadow.yaml build api
docker compose -p nz-uni-shadow -f compose.yaml -f compose.shadow.yaml run --rm shadow-trainer
```

The build needs package access. It installs `requirements-v4.txt`, copies
the 2023–25 training snapshot and builds its own V1 bundle. The one-off
trainer runs offline (no network), with a read-only root filesystem,
temporary scratch and separate writable report and candidate volumes.
It uses 60 trials by default. No host joblib files are mounted, and the
trainer has no observations volume. The staged model is **not** active.
Copy the 64-character ID printed after `Staged shadow:`. Replace
`CANDIDATE_SHA256` below with that ID:

```sh
docker compose -p nz-uni-shadow -f compose.yaml -f compose.shadow.yaml run --rm shadow-trainer python -m src.v4.release --activate CANDIDATE_SHA256
docker compose -p nz-uni-shadow -f compose.yaml -f compose.shadow.yaml --profile capture up -d --no-build --wait
docker compose -p nz-uni-shadow -f compose.yaml -f compose.shadow.yaml --profile capture logs --tail 10 collector
docker compose -p nz-uni-shadow -f compose.yaml -f compose.shadow.yaml exec api python -m src.models.monitor --mode shadow --days 30
```

Activation verifies the candidate's identity, model bytes, source and
runtime before switching **only** the candidate pointer. Keep volumes
operator-owned: checksums are not a defense against a malicious writer.
The API and collector mount the candidate store read-only. The collector
re-reads both active IDs on new issues and caches verified immutable
versions. To roll back a candidate, use its earlier compatible ID in the
activation command. Stop the project without removing the ledger:

```sh
docker compose -p nz-uni-shadow -f compose.yaml -f compose.shadow.yaml --profile capture down
```

## Native alternative

Use a dedicated Python 3.12 environment and a separate working copy for
a fresh deployment. On an existing installation, check V1 compatibility
first; a registry build activates its result. If the active V1 model is
already verified for this source revision, skip that build.

```sh
python -m pip install -r requirements-v4.txt
python -m src.models.registry
python -m src.v4.train --trials 60
python -m src.v4.release --activate CANDIDATE_SHA256
python -m src.ingestion.vintages --issue --shadow --loop
```

The last command sends public EMI requests. Run **one** collector per
ledger. Omit `--loop` for a single poll; omit `--shadow` to serve only V1.
For a local report, use a second terminal in the same environment:

```sh
python -m src.models.monitor --mode shadow --days 30
python -m src.models.monitor --mode shadow --days 30 --as-of 2026-12-01T00:00:00Z
```

The second invocation illustrates an earlier UTC cutoff; an empty ledger
cannot reconstruct unissued forecasts. With the API running, use
[`GET /v2/shadow`](http://127.0.0.1:8000/v2/shadow) for the rolling report.
`POST /v2/forecast` scores caller-supplied histories without writing to
the ledger. `GET /v1/monitor` keeps its separate live-label convention.

## Audit an issue

1. Fix the upcoming UTC half hour **before** polling. A fetch crossing the
   deadline cannot move its issue into the next slot. The loop polls once
   immediately, then at :25 and :55 UTC.
2. Reconstruct 1,345 slots from local observations seen by the input
   cutoff, including only completed intervals. Retain internal holes and
   absent trailing slots. Hash the region/unit schema, cutoff and ordered
   UTC nanoseconds plus MW values (explicit nulls). Both models receive
   separate copies of these exact values.
3. Commit V1 to `issued_v1` first. The optional `shadow_input_sha256` marks
   a requested run. The immutable `shadow_runs` row records completion,
   version when known, hash and either four valid lead forecasts or a
   failure. Wrong leads, crossing quantiles, invalid numbers and late
   results never enter scoring. A retry cannot replace a batch or add a
   proposal to an already served issue.
4. `shadow_failures` records failed poll, registry or issue attempts by
   scheduled slot, time, stage and exception type, without exception text.
   Process downtime produces no invented failure events. It still counts
   against scheduled availability. Both registries and SQLite are local;
   preserve the volumes and matching code when auditing a deployment.

For a specific logged `issue` and timezone-aware `cutoff`, with an existing
collector connection `db`, call `src.shadow.replay_input(db, issue, cutoff)`.
It reconstructs the original input vintage, checks its digest and returns
the series. It refuses requests not visible by that cutoff. This read
does not issue a new prediction.

## Interpret the numbers

- **Availability.** The window ends on the latest elapsed UTC half hour,
  with exactly 48 scheduled issues per elapsed day (1–366 days). It
  includes dates before startup. `missed = scheduled − served`.
  `requested = proposed + failed + late + unresolved`. An interrupted or
  not-yet-visible run stays unresolved. `failure_counts` counts observed
  attempts, including retries; it need not equal missed issues.
- **Maturity.** A lead refers to the half hour **starting** at issue + lead.
  For each target, freeze the last observation seen no later than its
  **end + 7 elapsed days**. Withdrawals count as missing; later revisions
  and first receipts after the deadline cannot rescue a missing label.
  This is a local revision convention, not a claim of official finality.
  Each horizon lists all scheduled, mature, available-label and paired
  counts. `paired_fraction` divides paired by mature scheduled slots,
  not by successes; it is null when no target has matured.
- **Pairs.** Compare the actual V1 served value against the V4 median,
  grouped by both versions, V1 policy, input delay and lead. Delay is
  issue minus the latest observed slot end. Each group reports its
  proposed, pending, missing-label and paired (`n`) counts. Scores are
  omitted if `n=0`. A negative `delta_mae_mw` favors V4. Bias is prediction
  minus actual. Also inspect high-load errors for actual demand ≥1,836 MW.
- **Uncertainty.** V4-only diagnostics include coverage and mean width for
  the central 50%, 80% and 90% intervals, weighted interval score (WIS,
  MW; lower is better), and Brier score for demand ≥1,836 MW. WIS is
  the sum of half the median absolute error and interval scores weighted
  by half their respective miscoverage levels, divided by 3.5. V1 does
  not serve a distribution, so no paired WIS improvement is claimed.

Check failures, coverage of the scheduled grid and delayed cohorts before
comparing losses. A collector running before the boundary will usually
lack at least one input. A handful of successful issues or a good average
on one delay stratum cannot establish performance across a winter.
This monitor does not certify a model or replace the complete-grid V1
winter check. Run the isolated tests without polling:

```sh
python -m pytest -q tests/test_shadow.py tests/test_operations.py
```
