# From a historical replay to an observable forecast

The public Streamlit app reads **saved research artifacts**. The separate local
service can score new UNI histories and an optional collector records what was
actually available. Neither is a grid-control system. No API key, paid host,
persistent remote job or public inference endpoint is assumed.

## Winter 2026: a complete target calendar

Each lead covers **4,416 distinct half-hour targets** from 1 June through
31 August (NZ time). May issues are included for targets at the start of
June. The learner was fitted through 2024; the neural weights were selected
on July–November 2025. This winter is out of fit but **already inspected**
in the January–October 2026 release. The rolling bands use only matured
errors under the replay's immediate-availability assumption. These are not
independent new trials. [Complete table](../reports/winter_2026.csv).

| Lead | Tree MAE | Blend MAE | Paired change [95% range] | Band coverage | High-load MAE | High-load bias |
|---|---:|---:|---:|---:|---:|---:|
| 30 min | 26.11 | 21.48 | −4.63 [−6.10, −3.35] | 89.8% | 23.65 | −8.18 |
| 1 h | 33.56 | 27.43 | −6.13 [−7.97, −4.51] | 89.6% | 32.41 | −13.07 |
| 6 h | 56.51 | 48.82 | −7.69 [−10.92, −4.73] | 89.0% | 63.03 | −21.35 |
| 24 h | 67.18 | 61.08 | −6.10 [−8.84, −3.99] | 89.0% | 90.87 | −64.85 |

Units are MW. Bias = forecast minus actual. **799** targets met the fixed
training cutoff of 1,836 MW. At the winter peak of 2,400 MW (7 August
07:30 NZST), the 24 h blend was only 2,105.79 MW. The neural-only model also
edged the blend on overall winter 24 h MAE (60.73 vs 61.08). Repeated
seven-day circular blocks, not individual rows, form the paired ranges
(2,000 draws). This measures variation within a single season, not uncertainty
between winters. See [evaluation design](forward_results.md).

## Start an isolated service

```bash
docker compose up -d --build --wait api
# Opt in to regular public EMI requests and persistent local receipts:
docker compose --profile capture up -d
docker compose --profile capture logs collector
docker compose --profile capture down
```

The API binds only to 127.0.0.1:8000. The named observations volume survives
a normal shutdown. Keep one collector per database. On the host, use Python
3.12 and the repository root instead of Docker:

```bash
python -m pip install -r requirements-api.txt
python -m src.models.registry
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# In another shell with the same environment:
python -m src.smoke
python -m src.ingestion.vintages --issue
python -m src.models.monitor --mode live
```

Use [interactive docs](http://127.0.0.1:8000/docs), `GET /health`,
`GET /v1/model`, `GET /v1/monitor` or send a complete historical window:

```python
import requests
from src.smoke import sample

r = requests.post("http://127.0.0.1:8000/v1/forecast", json=sample(), timeout=30)
r.raise_for_status()
print(r.json()["forecasts"])
```

The request supplies 1,345 consecutive UNI half-hour mean MW values, oldest
first, explicit timezone offsets, the start of the first observation and the
exclusive upper boundary of the last. At issue t, a lead h refers to
[t+h, t+h+30 min). **Point forecasts only**: the client has not supplied
a ledger of matured errors for valid rolling bands. The window is a caller
assertion, not proof of publication. The smoke test compares the ramp, tree
and blend with a held-out 15 November case at all four leads within 0.001 MW.

## Receipts, revisions and model versions

The collector queries the public [EMI demand report](https://www.emi.ea.govt.nz/Wholesale/Dashboards/SCP4JA/W_GD_C)
for today and the preceding 35 NZ dates. It timestamps the completed HTTP
response in UTC, hashes and compresses the source body, then stores each
receipt and changed slot in one SQLite transaction. Repeated identical values
do not become revisions; explicit nulls withdraw a value. An omitted row is
not treated as a withdrawal. Older revisions outside the polling window,
changes between polls and the publisher's exact release clock are unknown.
An as-of query requires **both** the receipt and slot end by the cutoff.
The local file is `data/interim/observations/uni.sqlite3`. The append-only
triggers guard application mistakes, not an administrator rewriting the file.

The first local sample, received at 2026-12-14 23:45:11 UTC, contained
1,700 values through 21:30 UTC: a **135-minute delay**. One sample is not
a service guarantee. The [Authority's real-time dispatch API](https://www.ea.govt.nz/data-and-insights/tools-and-apis/)
requires separate access and is not the historical regional series used here.

Run `python -m src.ingestion.vintages --loop --issue` for one immediate
poll then a poll five minutes before each half hour. It targets the next
boundary and records cutoff, creation time, latest observed end, model ID
and all horizons. No retroactive issuing. If the last reading is absent,
the served value uses the seasonal reference, **not** the raw blend.
[Simulated delays](lag_study.md) motivated this rule. Windows with more
than 12 missing inputs or no observation in the last eight slots fail closed.
At least one tail slot will normally be missing in a pre-boundary poll:
expect to measure the fallback frequently, not to reproduce the idealized
blend. The local ledger also retains experimental predictions for comparison.

The registry uses the verified training snapshot, the previously locked
blend weights, model bytes, dependency versions and source hashes. It
verifies checksums and compatibility before loading the local joblib bundle.
Only trust a registry you control: hashes are not signatures. To roll back,
restore matching source and dependencies, run
`python -m src.models.registry --activate VERSION_SHA256` and restart workers.
The API cannot choose a file or trigger retraining. Keep the same Docker
image or archive a trusted registry before replacing it. Do not expose this
unauthenticated development service to the internet.

## Monitoring and the next full winter

`python -m src.models.monitor` regenerates winter, [monthly drift](../reports/drift.csv)
and [reference bins](../reports/monitor_reference.json) from the frozen replay.
First-quarter 2026 demand deciles define the load population stability
index (PSI; 0.5 count smoothing). Review PSI ≥ 0.20 or MAE ≥ 1.25× the
first-quarter blend reference. These are review heuristics, not calibrated
statistical tests. Seasons, input lag and policy changes alone can trigger
them. Live monitoring scores served values by version and lead, over the
last 28 days, only after labels arrive. Fewer than 336 matched labels yields
“insufficient”. No automatic promotion, notification or trading occurs.

Keep the collector and one fixed version running **before 31 May 2027
00:00 NZST** through the arrival of the last August labels. Then run
`python -m src.models.monitor --mode winter-2027`. This separate gate
requires a complete target grid, issuance before the relevant boundary,
one version, all four leads and matured labels; missing issues are never
replaced with replays. The primary score is served MAE, with tree, raw
blend and baseline as comparators. Report the scoring cutoff because labels
can be revised. A real 2027 result cannot yet be reported.
