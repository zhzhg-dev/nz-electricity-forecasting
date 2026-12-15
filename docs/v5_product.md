# NZ Electricity Intelligence · V5 release plan

**Customer and job.** An analyst covering Upper North Island (UNI) checks the next
24 hours before a half-hour boundary. They need to know which loads are already
observed, when the peak is likely, how stale the inputs are and whether to escalate
for review. This is decision support. No trading orders, controls or financial advice.

## Operating contract, before fitting

* Separate retrieval, decision cutoff, issue boundary, last completed interval,
  last observed end and target start. Nominal issue is the upcoming half hour;
  the collector aims for five minutes before it. Distinguish the still-open slot
  from completed-but-missing slots. Never backfill an issue.
* V5 has its own append-only pilot. Produce a continuous half-hour profile through
  +24 h, including the four legacy leads. One planned gap is normal. Explicitly
  stress up to 12 trailing slots; 8–12 are **review only**, never silently treated
  as clean. Abstain on worse inputs. Keep V1/V4 and their validation rules intact.
* Predict before scoring. Learn on 2023–24, calibrate separately on 2025, freeze
  before the retrospective Jan–Nov 2026 audit. Primary: 6 h, five trailing slots
  absent, paired against four-week fallback, CatBoost V4 and N-HiTS. Report the
  easier one-slot case, severe gaps, NZ winter and conditional peak behavior.
  Match UTC keys; time blocks, not repeated scenarios, quantify uncertainty.
* Go/no-go: no automatic promotion. Require at least 30 consecutive days of
  genuine operation with matured labels, ≥99% on-time issuance, ≥95% of
  scheduled mature 6 h slots paired, and a subsequent winter peak audit.
  Require paired improvement against the actual reference, 87–93% overall
  coverage for a nominal 90% band, at least 85% on high loads and operator
  approval. These are proposed acceptance criteria, not service guarantees.
* External comparisons require documented comparable UNI definitions, units,
  and availability before cutoff. An unmatched national series or a price
  forecast is not a regional demand benchmark.

## Interaction design

White #FFFFFF surface, graphite #1C292E type, teal #007568 forecast, slate #6D8290
observations and ochre #996137 for review. Helvetica Neue / Segoe UI with tabular
figures, left-aligned. Preserve the legacy studies as evidence, not the front door.

    Product      Outlook   Network   Weather   Storage   Service   Research
    Region and time                         Source and issue controls
    Observations · missing tail | forecast fan and peak       Peak readout
    Half-hour detail / download / data contract

Use an elapsed-time strip with a visible measurement gap rather than a row
of summary cards: the difference between stale data and future targets is the
core question. Keep the operating state in words as well as color. Mobile
stacks the readout below the plot. The public site must not impersonate a
persistently monitored service.

## What shipped and what did not

**Pilot, release on hold.** The public dashboard starts on a replay. A second
mode fetches [EMI W_GD_C](https://www.emi.ea.govt.nz/Wholesale/Reports/W_GD_C)
on demand, caches the response for five minutes and shows the receipt time.
A browser request is not an issued forecast. There is no hosted 24/7 ledger
or external provider feed. The dashboard is a snapshot; refresh to check freshness.

The outlook uses numeric CatBoost trees fitted to errors around a blend of
four-week seasonal and recent ramp estimates. One direct model conditions on
lead, missing tail, recent changes, daily/weekly patterns and NZ calendar.
Calibration groups empirical errors by horizon, tail and **predicted** demand,
pooling load bins when fewer than 100 examples are available. Sorted residuals
give seven non-crossing quantiles and a smoothed exceedance estimate. No
Gaussian assumption or guarantee of conditional coverage is made. Peak time
is the largest *median* among the 49 starts, including +24 h. Its interval
and probability are for that half-hour, not for the maximum of a random path.

Fitting used 184,315 sampled cases (2023–24); 93,922 calibration cases end
before **24 Dec 2025 NZ**, leaving eight days before January. These are
sampled combinations, not independent readings. A fixed seed and snapshot
digest are stored in [the manifest](../models/v5_profile.json). The exporter
checks all native calibration predictions to 1e−7 MW. No pickle deserialization
is required to run the V5 forecasts. Checksums detect mismatches, not a
compromised source repository. Restart services after a model release.

| 6 h, 150 min unavailable | MAE, MW | 90% coverage | High-load coverage |
|---|---:|---:|---:|
| Seasonal fallback | 72.95 | — | — |
| V5 median and bands | 43.64 | 88.1% | 82.9% |
| V4 CatBoost | 42.67 | 90.1% | 77.8% |
| N-HiTS point check | 38.18 | — | — |

[16,008 matched cases](../reports/v5_primary.csv.gz) · [All stress tests](../reports/v5_profile.csv).
Jan–Nov 2026, 838 observed high loads (≥1,836 MW). Paired seven-day block
95% ranges for V5 minus reference MAE were −36.10 to −22.29 MW vs fallback,
+3.94 to +7.08 vs N-HiTS. V5 high-load bias was −58.26 MW. In winter the
profile MAE rose to 60.43 MW and coverage fell to 81.4%. **Do not promote.**
This is a replay on revised historical data with a simulated missing tail, not
a first-received dataset or an untouched trial. The historical V4 references
retain their own fitting calendars. Only four leads and five delays were audited
for the profile; intermediate horizons are not independently certified.
[N-HiTS](v5_nhits.md) is a separate check, not the interval centre.

[Weather](v5_weather.md), [network reconciliation](v5_hierarchy.md) and
[storage simulation](v5_storage.md) are separate historical evaluations,
not deployed inputs to the outlook. In particular, a regional load error is
not a financial return. A real [external comparison](v5_benchmark.md) needs
licensed, timestamped forecasts at the same regional definition.

## Run the pilot

From the repo root, Python 3.12, use a dedicated virtual environment:

```sh
python -m pip install -r requirements-v4.txt
python -m streamlit run app/streamlit_app.py
```

Optional local service (loopback only; the public dashboard is separate):

```sh
docker compose --profile pilot up -d --build api pilot
docker compose exec -T pilot python -m src.v5.collector --status
python -m src.v5.smoke
docker compose --profile pilot down
```

The writer waits for the next :25 or :55 UTC. Without Docker, use
`python -m uvicorn src.api:app` and, in a separate terminal,
`python -m src.v5.collector --loop`. Omit `--loop` for one real request, not
a backfill. Use exactly one writer per ledger. The local path is
`data/interim/observations/pilot.sqlite3`; Docker uses its own named volume.
Keep it private and backed up. Stopping the containers without deleting
volumes preserves history. A local Streamlit process cannot read a separate
Docker volume by default; inspect the matching API instead.

- **POST /v3/outlook**: stateless replay. See `src.v5.smoke.request_body()`
  for an example. Send region UNI, timezone-aware history_start_utc, issue_utc,
  cutoff_utc and values_mw (1,345 aligned half-hours, oldest first, null for
  unavailable readings). History ends exactly at issue. The cutoff must round
  up to that boundary. An unfinished observation is rejected, not silently used.
- **GET /v3/latest**: last unexpired pilot including status and provenance;
  503 if none. Check status before consuming. Review is not a usable signal.
- **GET /v3/readiness?days=30**: delivery and mature scoring windows, each
  ending at its own latest eligible boundary. **GET /health** only checks V1.

A five-minute-early run normally lacks **one** open half-hour. At most seven
trailing slots and six internal gaps may be eligible; eight to twelve trailing
slots are review-only. Worse gaps or missing seasonal anchors withhold the
forecast. A current receipt alone does not imply current readings. Expiry is
one boundary after issue. Retries cannot overwrite an issued prediction.
A missing or late outcome cannot be repaired using a revision received after
the six-hour target **ends + seven days**. Full 30-day scoring needs 1,440
scheduled issue slots plus this delay. Review per-version results and missed
issues before any manual approval; never pool versions as an acceptance test.

On an alert, inspect the last receipt and last completed reading, check the
source and clock, then check the writer and disk space. `--check` exits nonzero
on a stale heartbeat, review or no current forecast. If degraded, stop the
pilot and keep the existing V1/V4 policy; resume at the next boundary.
Before external deployment provision an authenticated gateway, rate limits,
durable storage with restore tests, on-call alert routing and an approved
data licence. The local service does not supply those controls.

## Reproduce the profile

Run `python -m src.v5.train`, then `python -m src.v5.evaluate` and
`python -m pytest -q tests/test_v5_desk.py` in a scratch checkout. The first
two commands regenerate the numeric bundle and the matched reports. Do not
replace a running service's files in place. For optional neural training see
[the separate instructions](v5_nhits.md).

Methodology tooling: the experimental design and evidence checks used
procedural guidance from Kassis, T., Agarwal, V., He, Y., Patel, D., &
Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural
Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065).
The reported metrics come from this repository's data and code.
