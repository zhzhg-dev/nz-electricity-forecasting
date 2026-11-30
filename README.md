# New Zealand electricity forecasting

How accurately can you forecast the Upper North Island's next electricity demand using only completed trading periods? This project answers that question at four horizons, shows where its uncertainty bands fail, and tests whether training across five NZ zones helps. A separate study asks whether machine learning adds anything to the system operator's price forecasts.

[Streamlit dashboard](https://nz-electricity-forecasting.streamlit.app/) · [Automated tests](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/workflows/ci.yml) · [Demand protocol](docs/demand_v2.md) · [Original v1 study](BASELINE_V1.md)

## Demand replay: forecast from the issue time

At **09:00**, the latest input is demand over **08:30–09:00**. The one-hour forecast predicts average MW over **10:00–10:30**. No realized target weather or final settlement prices enter this model. Because EMI publishes historical, potentially revised demand, interval-end availability is an explicit assumption, not a claim about a live feed.

The comparison uses identical half-hours for the forecast and a four-week benchmark: take the latest completed load and add the average change to the equivalent target over the previous four weeks. Three gradient-boosted quantile models per horizon estimate the median and a prediction band. Training ends in 2024; 2025 H1 calibrates the bands; the table replays July–December 2025. This period had already been examined in v1.

| Horizon | Matched periods | Model MAE (MW) ↓ | Four-week MAE (MW) ↓ | Coverage of nominal 90% band |
|---|---:|---:|---:|---:|
| 30 min | 8,827 | 17.76 | 22.40 | 87.2% |
| 1 h | 8,826 | 22.77 | 30.19 | 87.3% |
| 6 h | 8,816 | 43.26 | 68.69 | 85.8% |
| 24 h | 8,780 | 45.63 | 54.98 | 87.2% |

**A useful failure case:** at one hour, across 604 high-load periods, the calibrated conditional band covered 82.8% versus 59.4% for a fixed-width interval. Across all matched periods its average width increased from 83.47 to 114.52 MW and its interval score worsened. Better peak coverage costs precision elsewhere. See the [machine-readable results](reports/demand_v2_metrics.csv) and the [method and limitations](docs/demand_v2.md).

## Research studies

| Question | Evidence in this repository |
|---|---|
| Does sharing training data across NZ regions help? | [Five-region tree vs neural study](docs/regional_study.md). A two-hidden-layer, three-output MLP trained on UNI won all six horizon/fold comparisons. Pooling helped the tree at 6 and 24 h but hurt the neural model. These are **development folds**, not a replacement dashboard score. [Full table](reports/regional_study.csv). |
| Do actual weather forecasts add signal? | [Weather-vintage ablation](docs/weather_study.md). On eight December test runs, adding archived Auckland and Whangārei temperatures reduced 6 h MAE from **57.42 to 54.16 MW** and 24 h MAE from **38.47 to 36.55 MW**. These comparisons use identical issue times within each horizon and assume forecasts arrive eight hours after initialization. Gains are not established year-round. |
| Can an ML alert beat the official nodal forecast? | [Ōtāhuhu price spike benchmark](docs/prss_benchmark.md). On 1,440 matched April 2026 periods, average precision was **0.906 for raw PRSS**, 0.901 for logistic regression and 0.827 for boosting. With March-frozen cutoffs, boosting warned before 6 of 102 events; raw PRSS warned before none but sent just two alerts. The training-price threshold was exceeded in 57.9% of April periods, so this was no longer a rare-event regime. |
| Does the frozen demand model generalize into 2026? | [Actual January–October forward results](docs/demand_v2.md#frozen-forward-evaluation-januaryoctober-2026). All four point forecasts beat the ramp baseline. At one hour, MAE was **27.85 vs 33.41 MW** on 14,590 matched periods (16.7% lower), but the nominal 90% interval covered only **81.2%**. [Cloud run](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/runs/46332755285). |

## Research grounding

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
python -m src.pipeline replay     # reproduce the v2 demand table and dashboard predictions offline
python -m pytest -q             # tests, including leakage, vintage matching, DST and dashboard timing
```

The [pinned demand snapshot](data/snapshots/uni_demand_2023_2025.csv.manifest.json) records its EMI source, digest, time convention, 52,608 half-hours and 84 missing demand values. To regenerate from the [Electricity Authority's demand report](https://www.emi.ea.govt.nz/Wholesale/Dashboards/SCP4JA/W_GD_C), run `python -m src.ingestion.demand_snapshot`. See each study above for its own inputs and commands. The [v1 reproduction guide](BASELINE_V1.md#how-to-run) covers the original observational-weather and regional price pipeline.

This is a historical research demonstration, not an operational dispatch or trading service.
