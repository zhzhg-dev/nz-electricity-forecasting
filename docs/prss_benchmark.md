# One-hour price spike replay at Ōtāhuhu (OTA2201)

[April scores](../reports/prss_2026_april.json) · [125 upstream archives and checksums](../reports/prss_2026_april_sources.json)

Can a statistical model improve the ranking of impending nodal price spikes over the system operator's existing short-horizon price schedule? The unit of evaluation is one half-hour at the same node in both the forecast and the eventual settlement label. The regional UNI dashboard uses a different price series. Do not merge scores or thresholds across those two targets.

## Frozen study

| Choice | Specification |
| --- | --- |
| Origin and target | Issue on a half-hour boundary, forecast a half-hour beginning 60 minutes later. All feature joins use UTC. The dates below use Pacific/Auckland. |
| Training | January–February 2026. Define a spike once as the nodal final price strictly above the 95th percentile of **all eligible training labels**, including labels whose corresponding PRSS forecast was missing. |
| Operating-point validation | March 2026. Freeze a cutoff per model allowing at most three alert periods per calendar week on average in this window; tied scores at the boundary are excluded as a group. |
| Label maturity | Exclude seven days after each training/validation target period ends when deciding whether its label was mature at the next split. This is a prespecified proxy for ordinary settlement latency; historical disputes and revisions may take longer. |
| Evaluation | April 2026. Require issue time on/after the split and target start before May. Rank all models on identical periods with final price and eligible PRSS. Also count all labelled spikes, contiguous spike events and grid coverage, including periods where PRSS could not serve. |
| Comparators | Raw official PRSS price (ranking only); regularised logistic regression; histogram gradient boosting. The latter two share the same information. |
| Learned inputs | Latest PRSS level, change from the previous eligible vintage for the same target, latest run age, count of eligible distinct vintages, local time-of-day sine/cosine. |
| Outputs | Average precision (AP), Brier loss for probability-producing models, matched/labelled grid counts, alert and false-alert counts, known event count, events warned before onset and median warning lead. |

This is a single-node, one-month test. Inspect the positive counts whenever interpreting AP or comparing models. Missing final labels split observed events. An alert counts as advance warning only if its target is within the actual event and the alert would have been issued **strictly before** that event began. Small or tied score samples can use less than the full validation alert budget.

## Measured results: April 2026

The [hosted run](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/runs/46333072705) retrieved all 121 daily forecast archives and four monthly settlement files. All 1,440 eligible OTA2201 test periods had both an eligible PRSS vintage and a final price. The first two target periods of 1 April are excluded because their forecasts would have been issued in March. The April daylight-saving clock change adds two periods to the calendar month.

| Model | Average precision ↑ | Brier loss ↓ | Alert periods | False alert periods | Events warned before onset |
|---|---:|---:|---:|---:|---:|
| Official PRSS price | 0.906 | — | 2 | 0 | 0 / 102 |
| Logistic regression | 0.901 | 0.185 | 2 | 0 | 0 / 102 |
| Histogram gradient boosting | 0.827 | 0.250 | 27 | 2 | 6 / 102 |

**The official forecast ranked high prices best.** The training-period 95th percentile was NZ$95.89/MWh; 834 of the 1,440 April periods (57.9%) exceeded it. Thus April's positive label mostly denotes prices above a historical level, **not** rare April extremes. The no-skill AP reference in this cohort is 0.579.

Ranking is distinct from issuing an early warning: under the validation-frozen alert cutoffs, the official ranking signalled two positive periods but neither alert preceded its event onset. Boosting alerted on 27 periods, including two false positives, and warned six events in advance (median lead 60 minutes among those six). The three-alerts-per-week budget applied to **validation**, not a hard April cap. These operating points have different alert volumes: the six warnings do not show superiority at equal April cost. See the [original machine-readable study summary](../reports/prss_2026_april.json).

## Data and timing

The [matched-budget audit](alert_audit.md) compares 2, 12 and 27 retrospective
picks and separates 101 verifiable onsets from the left-censored first stretch.
The original count above describes all 102 observed runs, including that stretch.

The [EA forecast archive schema](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/forecast-prices/) defines six headerless columns, including point of connection, trading day/period and **model run time**. [PRSS schedules](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/forecast-prices/prss/) usually run about three minutes past each half hour and cover eight trading periods. EMI archives the previous day's files the following morning. The simulated original-market availability time used here is **run time plus 10 minutes**, not an independently verified WITS publication timestamp. At 09:00, for instance, a run from 08:55 cannot be used. Vary `--lag-minutes` for sensitivity analysis; exact as-published evaluation requires delivery timestamps.

The pipeline downloads one forecast ZIP per day including the preceding warm-up day, and complete monthly [final energy price CSVs](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/dispatch-and-pricing/final-energy-prices/) for the same node. The [5 April 2026 archive](https://emidatasets.blob.core.windows.net/publicdata/Datasets/Wholesale/ForecastPrices/PRSS/2026/PRSS20260405.zip) appends a seventh field; the parser uses the first six only. It keeps repeated autumn trading periods distinct using elapsed time since local midnight. Ambiguous unoffset autumn *run timestamps* are discarded. A check against the two daily archives and April settlements matched all 50 OTA2201 target periods on the 5 April clock-change day. Missing archives (HTTP 404) remain forecast gaps. A missing complete final-price file or conflicting nodal rows stops the run.

## Reproduce

From the repository root in the project's Python 3.12 environment:

```bash
python -m pytest -q tests/test_prss_benchmark.py
python -m src.models.prss_benchmark --output reports/prss_run
```

The default run requests 121 daily ZIPs and four monthly final-price files. It caches them in `data/raw/prss`; reruns reuse this snapshot. To create a new snapshot use another `--cache` directory. A successful run writes `metrics.json`, `predictions.csv.gz` and `sources.json` (exact URLs, SHA-256 digests, sizes and missing requests). Each prediction exports the chosen run, issue time, target time, nodal settlement value, scores and alert flags.

The read-only [GitHub Actions study](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/workflows/prss-study.yml) runs the same command after relevant changes on main or on manual dispatch. The **prss-ota2201** artifact contains the result bundle; a failed run preserves the diagnostic log. The model emits no measured comparison until actual upstream files have been processed.
