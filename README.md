# New Zealand electricity forecasting

A 24-hour demand outlook for New Zealand's Upper North Island. Inspect the most recent usable readings, the missing interval, expected peak and uncertainty before each half-hour boundary. Historical replay is the default. Choose **Latest EMI readings** for an on-demand preview, not a continuously issued forecast.

[Interactive case study](https://zhzhg-dev.github.io/nz-electricity-forecasting/) · [Streamlit dashboard](https://nz-electricity-forecasting.streamlit.app/) · [Automated tests](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/workflows/ci.yml) · [Forward study](docs/forward_results.md) · [Original v1 study](BASELINE_V1.md)

**Replay [3 June at 18:00](https://zhzhg-dev.github.io/nz-electricity-forecasting/?day=2026-06-03&slot=36#forecast).**
The noon model assigned an 18.2% chance to the 6 pm peak. Switch from
20% to 10% to see the extra peaks caught and the false alarms incurred
on the same historical sample. Explore 334 NZ dates, pin a half-hour
and share that view. The [case study and offline export](docs/showcase.md)
need neither a running model nor access to the private trial.

**Try [a biased reading at a nine-hour delay](https://zhzhg-dev.github.io/nz-electricity-forecasting/?signal=bias100&gap=9#signal).**
Switch from a +100 MW bias to random noise. The bars show where six-hour
forecast error rises or falls, with a CSV for all six delays. This simulation
is separate from the [private receipt-time replay](docs/nowcast.md#replay-actual-report-vintages).

## V9 · when does the peak begin?

In 2026 replay the old warning hit **66 of 141** starts exactly, or
**121** if up to one hour early was useful. An adjacent-risk rule hit
**72** exactly but only **98** with that same allowance. CatBoost ranked
starts best yet sent 12 more false notifications than the old warning.
[Timing, false alarms and the decision to keep the baseline](docs/v9.md)

## V8 · high-load warnings at six hours

At a 20% threshold the weather baseline covered **231 of 278** starts,
but only **116** were new alarms targeting the exact start. Weather-corrected
classification missed fewer high half-hours yet covered seven fewer starts.
[Which warning would you trust?](docs/v8r.md)

## V8 · forecast temperature across two winters

With 12 hours of recent load hidden, adding temperature reduced six-hour
MAE from **41.56 to 36.90 MW** on 30,585 matched half-hours. Winter MAE
fell **17.85%**. Correcting the two interval tails separately did not pass.
[Historical replay, weather caveats and replication](docs/v8q.md)

## V8 · does matching the local clock help?

Across 45,007 matched half-hours, civil-time lags cut MAE by **1.55 MW**
in the four weeks from each clock change but added **0.29 MW** elsewhere.
The overall gain was just **0.043 MW**. No model change.
[Three-year comparison and coverage gaps](docs/v8.md) · [Reproduce](docs/v8.md#reproduce)

## V7 · what helps when readings arrive late?

At a simulated 12-hour data gap, the six-hour forecast's mean absolute error
fell from **43.50 to 39.47 MW** with a weather-aware quantile model.
The nominal 90% band covered 88.9% overall after calibration but only 72.5%
in April. This is an offline challenger, not a change to the dashboard.
[Read the comparisons and failure cases](docs/v7.md) · [Reproduce the tables](docs/v7.md#reproduce)

## V6 · do better forecasts change decisions?

| Question | Evidence from 16,008 matched half-hours, Jan–Nov 2026 |
|---|---|
| [Which peaks were missed?](https://nz-electricity-forecasting.streamlit.app/?view=warnings) | At six hours with a 150-minute data gap, the dynamic probability blend and weather specialist both caught **121/141** event starts. One fewer missed half-hour cost three extra false alerts. [Evaluation](docs/v6_mix.md) |
| [Do errors coincide with high prices?](https://nz-electricity-forecasting.streamlit.app/?view=exposure) | Forecast temperature reduced gross price-weighted mismatch by **9.35%** against the no-weather specialist. A synthetic 1% load share at Ōtāhuhu, not realised savings. [Assumptions](docs/v6_exposure.md) |

These are historical replays, not live results. The separate [30-day prospective
trial](docs/v6.md) fixes its calendar and model hashes before the first issue,
keeps outages in the denominator and waits seven days after target end before
scoring. The public app has no access to the private trial ledger.
For a local Windows trial, [enable free login recovery](docs/v6.md#windows-recovery).
The worker resumes the existing calendar, retries transient EMI failures
inside the same five-minute window and keeps missed slots in the audit.

[Live EMI compatibility](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/workflows/emi-check.yml)
checks the public feed and the six-hour models independently of the laptop.
[Compare the checks with missed local windows](docs/offhost.md). A passing
check is not a delivered forecast, a backup or a change to the trial score.
To move formal collection to an existing always-on computer, use the
[paused V6 handoff](docs/v6_handoff.md), including both research ledgers.

For a running trial, [save a private checkpoint and rehearse recovery](docs/continuity.md)
between windows. Check `python -m src.v6.phase_check` for the achievable
delivery and pairing ceilings, and `python -m src.v6.point_audit` for the
stored V5 / N-HiTS comparison by NZ target date. The optional observation
bridge after the field phase cannot extend the trial or issue forecasts.

[When readings are 4–18 hours behind](docs/long_gap.md), a separate
six-hour model can record a research estimate without relaxing delivery
rules. The feed audit counts blocked receipts too. On the fixed historical
replay, MAE at a 12-hour gap was 43.50 MW vs 72.90 MW for the four-week
median. This is not a live accuracy claim.

**[Which missing forecasts could be studied?](docs/long_gap.md#available-inputs-versus-saved-forecasts)**
On the private host, `python -m src.v6.route_audit` assigns every elapsed
issue to one input route. `python -m src.v6.gap_evidence` checks the much
smaller set actually saved before deadline, with seven-day label locks,
NZ target-time bands and paired errors by date. Neither issues a forecast.

**[What if no report arrives?](docs/long_gap.md#when-the-download-itself-fails)**
The local Service view distinguishes failed requests from late readings.
During a network outage it can show a temporary research estimate based on
the last verified history. It never enters delivery, training or live scores.
Run `python -m src.v6.outage` for request diagnostics and
`python -m src.v6.outage_replay` for the separate historical check.

[Transpower signal check](docs/grid_signal.md) tests whether four recent
Northland and Auckland load features improve the six-hour estimate. It
compares two residual models on the same prospective, time-locked outcomes.
Opt-in only; no live readings are distributed here. On the private host,
[`python -m src.v6.grid_signal evidence`](docs/grid_signal.md#same-window-evidence)
shows what is still waiting for a label, whether each fit has enough data,
and how the two six-hour strategies compare on identical issue times.

**Which hours have no evidence?** The private Service page and
[`python -m src.v6.dayparts`](docs/v6.md#two-clocks-for-coverage) separate
recent delivery by issue time from locked errors by target time. A missing
morning forecast is not a zero error. A separate
[outage comparison](docs/grid_signal.md#outage-only-transfer) records
prospective baselines and, once trained, paired corrections even when
EMI times out. Neither changes the official delivery rate.

[When does a live signal help?](https://nz-electricity-forecasting.streamlit.app/?view=service)
At a nine-hour reading gap, the new closing half-hour estimate scored
**42.90 MW MAE** vs 72.99 MW for a four-week median. In a separate
six-hour simulation, a biased signal made every gap worse. [Replay and
private calibration protocol](docs/nowcast.md). No live gain is claimed.

## Run locally, move the ledger later

The same CPU inference code runs on a laptop and a single Linux VM. No hosted
database, GPU, account or paid service is needed for an offline rehearsal.
From a Python 3.12 virtual environment:

```sh
python -m pip install -r requirements-api.txt
python -m src.runtime doctor
python -m src.runtime rehearse --demo
```

For an **opt-in** trial, set `NZ_PILOT_DIR` to a fresh absolute local directory.
`python -m src.runtime run --days 7` polls EMI in the foreground; `python -m src.runtime audit`
separates missing attempts, failed runs, delayed inputs and usable issues. The public
desk is independent of this private ledger. [Architecture, migration and rollback / 中文操作手册](docs/free-first.md).

## V5 · analyst pilot

| Workspace | What to check |
|---|---|
| [Outlook](docs/v5_product.md) | 49 half-hour starts, seven quantiles and the probability of exceeding or reaching 1,836 MW. Toggle outcomes, compare [N-HiTS](docs/v5_nhits.md) at four leads and export a CSV. |
| [Network](docs/v5_hierarchy.md) | Reconcile five zones to two islands and a derived total. A 416.70 MW aggregation gap disappears; MinT has no clear edge over simply adding the zones. |
| [Weather](docs/v5_weather.md) | On 16,008 delayed six-hour targets, forecast temperature reduced the specialist's MAE from 41.46 to 38.80 MW. High-load bias remains −42.42 MW. Research only. |
| [Storage](docs/v5_storage.md) | Simulate a 1 MW / 2 MWh battery at three alternative nodes. The official price forecast did not establish a margin advantage at Ōtāhuhu. |
| [Service](docs/v5_product.md#run-the-pilot) | Separate on-time delivery, input freshness and D+7 outcome matching. **Release on hold.** No comparable [external UNI forecast](docs/v5_benchmark.md) supplied. |

The profile trades point accuracy for a continuous forecast and delay handling.
With a 150-minute gap, six-hour median MAE was **43.64 MW** versus **72.95 MW**
for the fallback and **38.18 MW** for the neural point check. The 90% band
covered 88.1% overall, but only 82.9% at high load. These are simulated delays
on previously examined data. The pilot does not replace V1 or V4.

## Research · V4 when the newest meter readings are missing

At a six-hour lead, hiding the last 150 minutes of demand changes which model
is useful. The table compares **16,008 identical targets** from January–November
2026. Values are mean absolute error in MW; lower is better.

| Available history | Current rule | CatBoost median | Gated mix | N-HiTS | PatchTST |
|---|---:|---:|---:|---:|---:|
| Latest period present | 37.79 | 40.56 | 39.75 | 36.79 | 37.92 |
| Latest five periods hidden | 72.95 | 42.67 | 41.85 | 38.18 | 39.56 |

The current rule switches from a neural/tree blend to a seasonal median.
The multi-rate network was the best delayed point forecast in this comparison.
The separate **shadow** API returns seven CatBoost quantiles and a high-load
probability. Its 90% interval covered 90.1% of delayed targets but only 77.8%
at high demand. These are retrospective simulations, not live improvements.
No candidate automatically replaces the current rule.

[Explore delayed forecasts](https://nz-electricity-forecasting.streamlit.app/?view=studies&study=v4) ·
[Methods and reproduction](docs/v4.md) · [Chronos-2 and weather](docs/v4_chronos.md) ·
[Warning thresholds](docs/v4_events.md) · [Prospective tracking](docs/PRODUCTION_MONITORING.md)

## Field studies · what survives outside the original replay?

Select **Research → Field studies** in the dashboard. The experiments below are retrospective and use different comparison groups. They do not replace the locked November result.

| Question | Finding and decision |
|---|---|
| [Can the model handle winter?](docs/operations.md) | Across all 4,416 June–August targets per lead, 1 h blend MAE was **27.43 vs 33.56 MW** for the original tree. At high load the 24 h model underpredicted by **64.85 MW** on average. Winter 2027 scoring requires timestamped forecasts, not a reconstruction. |
| [Does forecast weather help year-round?](docs/annual_weather.md) | On 17,519 matched targets, archived Auckland temperature reduced 6 h / 24 h MAE by **8.43% / 9.42%** versus the same model without weather. It did not consistently improve the existing blend. |
| [Are bigger models better?](docs/deep_study.md) | The frozen blend beat both compact PatchTST and TFT in all eight matched comparisons. Six epochs and a single seed limit the conclusion. |
| [What if demand arrives late?](docs/lag_study.md) | Hiding one reading drove November 6 h blend MAE from **30.46 to 130.01 MW**. The four-week same-slot median scored **35.51 MW**. The collector switches to that fallback when the last input is absent. |
| [Can ML correct nodal prices?](docs/nodal_prices.md) | At three nodes across 52,497 matched forecasts, boosting nudged RMSE down from **54.41 to 54.20** but increased MAE from **14.87 to 15.03 NZD/MWh**. Retain official PRSS as a comparator. |
| [Does better ranking mean earlier alerts?](docs/nodal_study.md) | A dynamic PRSS margin ranked spikes best (AP 0.810), but under the same rolling cap raw PRSS warned of **55/1,000** starts versus 34 for the margin. Neither result supports unattended warnings. |

**[Run the original API and collector](docs/operations.md)** · FastAPI with versioned offline fits, optional EMI polling, an append-only SQLite ledger and drift checks. V5 uses a separate pilot database.

## November 2026: a new month, scored after locking the models

At one hour, a neural network correcting the four-week ramp, blended with the original boosted tree, reduced mean absolute error from **28.73 to 26.94 MW** across 1,438 matched forecasts. The network alone reached 27.19 MW. A rolling interval based on completed forecast errors raised coverage from **70.7% to 89.4%** but increased mean width from 80.13 to 121.07 MW. Rolling calibration on the tree alone reached 89.8% coverage at a wider 132.44 MW.

| Lead | Matched | Ramp MAE | Tree MAE | Neural MAE | Blend MAE | Blend coverage |
|---|---:|---:|---:|---:|---:|---:|
| 30 min | 1,439 | 26.23 | 25.73 | 24.16 | 24.04 | 91.2% |
| 1 h | 1,438 | 30.12 | 28.73 | 27.19 | 26.94 | 89.4% |
| 6 h | 1,428 | 45.01 | 31.10 | 31.29 | 30.46 | 91.5% |
| 24 h | 1,392 | 41.24 | 32.36 | 31.05 | 30.29 | 92.2% |

MAEs are in MW. November had **no** periods at or above the training high-load threshold. The six-hour error difference is small relative to week-to-week variation. See the [locked comparison rules](docs/forward_protocol.md), [limitations and uncertainty](docs/forward_results.md) and [all monthly results](reports/forward_monthly.csv). The default dashboard uses this study; the earlier tree replay stays available separately.

## Original demand replay: forecast from the issue time

At **09:00**, the latest input is demand over **08:30–09:00**. The one-hour forecast predicts average MW over **10:00–10:30**. No realized target weather or final settlement prices enter this model. Because EMI publishes historical, potentially revised demand, interval-end availability is an explicit assumption, not a claim about a live feed.

The comparison uses identical half-hours for the forecast and a four-week benchmark: take the latest completed load and add the average change to the equivalent target over the previous four weeks. Three gradient-boosted quantile models per horizon estimate the median and a prediction band. Training ends in 2024; 2025 H1 calibrates the bands; the table replays July–December 2025. This period had already been examined in v1.

| Horizon | Matched periods | Model MAE (MW) ↓ | Four-week MAE (MW) ↓ | Coverage of nominal 90% band |
|---|---:|---:|---:|---:|
| 30 min | 8,827 | 17.76 | 22.40 | 87.2% |
| 1 h | 8,826 | 22.77 | 30.19 | 87.3% |
| 6 h | 8,816 | 43.26 | 68.69 | 85.8% |
| 24 h | 8,780 | 45.63 | 54.98 | 87.2% |

**A useful failure case:** at one hour, across 604 high-load periods, the calibrated conditional band covered 82.8% versus 59.4% for a fixed-width interval. Across all matched periods its average width increased from 83.47 to 114.52 MW and its interval score worsened. Better peak coverage costs precision elsewhere. See the [machine-readable results](reports/demand_v2_metrics.csv) and the [method and limitations](docs/demand_v2.md).

## Earlier research studies

| Question | Evidence in this repository |
|---|---|
| Does sharing training data across NZ regions help? | [Five-region tree vs neural study](docs/regional_study.md). A two-hidden-layer, three-output MLP trained on UNI won all six horizon/fold comparisons. Pooling helped the tree at 6 and 24 h but hurt the neural model. These are **development folds**, not a replacement dashboard score. [Full table](reports/regional_study.csv). |
| Do actual weather forecasts add signal? | [Weather-vintage ablation](docs/weather_study.md). On eight December test runs, adding archived Auckland and Whangārei temperatures reduced 6 h MAE from **57.42 to 54.16 MW** and 24 h MAE from **38.47 to 36.55 MW**. These comparisons use identical issue times within each horizon and assume forecasts arrive eight hours after initialization. Gains are not established year-round. |
| Can an ML alert beat the official nodal forecast? | [Ōtāhuhu price spike benchmark](docs/prss_benchmark.md). On 1,440 matched April 2026 periods, average precision was **0.906 for raw PRSS**, 0.901 for logistic regression and 0.827 for boosting. With March-frozen cutoffs, boosting warned before 6 of 102 events; raw PRSS warned before none but sent just two alerts. The training-price threshold was exceeded in 57.9% of April periods, so this was no longer a rare-event regime. |
| Does the frozen demand model generalize into 2026? | [Actual January–October forward results](docs/demand_v2.md#frozen-forward-evaluation-januaryoctober-2026). All four point forecasts beat the ramp baseline. At one hour, MAE was **27.85 vs 33.41 MW** on 14,590 matched periods (16.7% lower), but the nominal 90% interval covered only **81.2%**. [Cloud run](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/runs/46332755285). |

## Research grounding

The [equal-count price audit](docs/alert_audit.md) separates ranking from the original, unequal number of alerts. At 27 retrospective picks, boosted trees warned before 6 of 101 verifiable onsets with two false alerts; official PRSS warned before one with none. Ranking a whole month in hindsight is **not** an operational policy.

The interval study adapts [Romano, Patterson & Candès' conformalized quantile regression](https://papers.neurips.cc/paper/8613-conformalized-quantile-regression); we report observed coverage, not an exchangeability guarantee for dependent loads. The five-zone experiment tests the [local versus global forecasting distinction](https://robjhyndman.com/publications/global-forecasting/) on these data. The price study follows [Lago et al.'s benchmark principle](https://doi.org/10.1016/j.apenergy.2021.116983) by including an external comparator; their day-ahead price results are not evidence about this NZ one-hour task.

## Run locally

Python 3.12, CPU only. From the checkout root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

The dashboard starts from saved predictions, needs no secrets or live requests, and lets you choose an issue time and horizon to compare the actual, prediction, interval and benchmark. The legacy view retains regional price spike scores; those scores are **not calibrated probabilities**.

```bash
python -m src.pipeline forward    # reproduce the default dashboard, including the November holdout
python -m src.models.alert_audit  # verify and rescore the archived April price rankings
python -m src.pipeline replay     # reproduce the unchanged v2 demand replay
python -m pytest -q             # tests, including leakage, vintage matching, DST and dashboard timing
```

The [pinned demand snapshot](data/snapshots/uni_demand_2023_2025.csv.manifest.json) records its EMI source, digest, time convention, 52,608 half-hours and 84 missing demand values. To regenerate from the [Electricity Authority's demand report](https://www.emi.ea.govt.nz/Wholesale/Dashboards/SCP4JA/W_GD_C), run `python -m src.ingestion.demand_snapshot`. See each study above for its own inputs and commands. The [v1 reproduction guide](BASELINE_V1.md#how-to-run) covers the original observational-weather and regional price pipeline.

This is an analyst pilot and historical research workspace, not an operational dispatch or trading service.
