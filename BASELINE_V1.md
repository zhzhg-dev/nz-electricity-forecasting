# V1 historical baseline: demand forecasting and price spike ranking

This is the original experiment and its original results. For the default dashboard, explicit issue-time convention, stronger demand benchmark and new studies, see the [project overview](README.md). V1 and v2 do not forecast from the same information set; their published MAEs are not a head-to-head comparison.

An end-to-end machine learning system using real New Zealand electricity-market and weather data to forecast electricity demand and estimate wholesale price-spike risk.

[![CI](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/zhzhg-dev/nz-electricity-forecasting/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://nz-electricity-forecasting.streamlit.app/)

![One-hour forecast](reports/figures/forecast_vs_actual.png)

## Problem

Electricity demand has strong daily and weekly rhythms, but weather, holidays and changing consumption patterns make operational forecasts difficult. Wholesale prices are harder still: spikes are rare, regime-dependent events where a high ROC-AUC can coexist with weak practical precision.

This project tackles two linked tasks for the **Upper North Island (UNI)**:

1. forecast regional demand 30 minutes, 1 hour, 6 hours and 24 hours ahead;
2. rank the risk that the wholesale price one hour ahead exceeds a high-price threshold; the classifier score is not a calibrated probability.

The application is a historical demonstration, not an operational forecast or market-advice product.

## Why this matters

Accurate short-term demand forecasts help market participants reason about balancing, scheduling and capacity. A spike early-warning score can support risk monitoring, but only when rare-event prevalence, threshold choice and false alarms are presented honestly. The project therefore emphasises data lineage, daylight-saving handling, leakage-safe validation and error analysis rather than a single headline score.

## Architecture

```mermaid
flowchart TD
    A["Electricity Authority EMI reports"] --> C["Validation and UTC conversion"]
    B["Open-Meteo historical weather"] --> C
    C --> D["30-minute alignment"]
    D --> E["Leakage-safe feature engineering"]
    E --> F["Expanding-window validation"]
    F --> G["Demand forecasting"]
    F --> H["Price-spike classification"]
    G --> I["Error analysis and explanations"]
    H --> I
    I --> J["Saved artifacts and Streamlit dashboard"]
```

## Data sources

The pipeline downloads and caches source responses; no pre-cleaned Kaggle dataset is used.

| Dataset | Exact source | Coverage used | Native resolution | Rows used before modelling |
|---|---|---|---:|---:|
| Regional demand | [Electricity Authority EMI — Demand trends (`W_GD_C`)](https://www.emi.ea.govt.nz/Wholesale/Dashboards/SCP4JA/W_GD_C) | 2023-01-01–2025-12-31, UNI | 30 min | 52,608 |
| Regional final price | [Electricity Authority EMI — Wholesale price trends (`W_P_C`)](https://www.emi.ea.govt.nz/wholesale/Reports/w_p_c) | 2023-01-01–2025-12-31, UNI | 30 min | 52,608 |
| Weather | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) at Auckland (−36.8485, 174.7633) | buffered UTC coverage around the same local dates | 1 hour | 26,352 |

Variables: demand in GWh converted to average MW, regional price in NZD/MWh, temperature, apparent temperature, relative humidity, precipitation and 10 m wind speed.

Each cached raw response has sidecar metadata containing its full source URL, retrieval time, size and SHA-256 digest. See [the data-source plan](docs/data_source_plan.md) for the scope decision.

## Data pipeline and quality challenges

The project did not begin with one clean modelling table. Market and weather data came from separate systems with different frequencies and time conventions.

- EMI uses local `Pacific/Auckland` market time. On the autumn DST transition it represents the extra periods as `02:40` and `02:50`; the parser maps these to the second `02:00` and `02:30` occurrences before converting to UTC.
- After conversion, the 52,608-period UTC market index has no duplicate or missing timestamps.
- Demand contains **84 missing values**; prices contain none. Missing demand targets are not filled. Rows affected by missing targets, lags or strict rolling windows are excluded from modelling.
- The maximum observed price is **NZ$5,770.93/MWh**. It is retained because extreme prices are the subject of Task B, not assumed to be bad data.
- Hourly weather has no missing observations after alignment. Each observation is carried to the following half hour only; demand and price targets are never forward-filled.
- Demand ranges from 748 to 2,418 MW and has no negative values.

The machine-readable report is in [`reports/data_quality_report.json`](reports/data_quality_report.json).

## Feature engineering

Features available at each prediction origin include:

- target-period calendar, weekend, New Zealand public-holiday and cyclical encodings;
- current demand plus 30-minute lags at 1, 2, 3, 6, 12, 48, 96 and 336 periods;
- shifted rolling demand means over 3 hours, 6 hours, 24 hours and 7 days, plus 24-hour volatility;
- current and lagged wholesale prices and recent price volatility for the spike model;
- temperature, humidity, wind, precipitation, apparent temperature, 1-hour temperature change, and heating/cooling-degree features.

All rolling statistics are shifted before calculation. Targets are shifted forward from the prediction origin, so no feature contains the target period's demand or price.

## Models

Demand candidates:

- Ridge regression;
- Extra Trees;
- histogram gradient boosting.

Price-spike candidates:

- class-weighted logistic regression;
- class-weighted random forest;
- class-weighted histogram gradient boosting.

No GPU or deep-learning framework is required. A compact boosting artifact is preferred when its expanding-window MAE is within 2% of the best candidate; otherwise the validation winner is retained.

## Time-series validation

Random train/test splitting is never used.

- Expanding validation blocks: 2023 H2, 2024 H1 and 2024 H2.
- Additional model/feature selection block: 2025 H1.
- Final model fit: all eligible rows before 2025-07-01.
- Untouched holdout: 2025-07-01 through 2025-12-31.
- The price threshold is fitted only on target prices before 2025-01-01.
- The classifier decision cutoff (0.675) is selected on 2025 H1, then frozen for the holdout.

## Results

### Demand forecasting — final holdout

| Horizon | Selected model | MAE (MW) | RMSE (MW) | sMAPE | Strongest naive baseline | Baseline MAE (MW) | Improvement |
|---|---|---:|---:|---:|---|---:|---:|
| 30 minutes | HistGradientBoosting | 10.53 | 14.41 | 0.74% | Previous period | 39.05 | 73.05% |
| 1 hour | HistGradientBoosting | 17.20 | 23.06 | 1.22% | Previous week | 74.36 | 76.87% |
| 6 hours | HistGradientBoosting | 39.73 | 53.07 | 2.78% | Previous week | 74.35 | 46.56% |
| 24 hours | Extra Trees | 44.98 | 61.78 | 3.10% | Previous week | 74.23 | 39.41% |

The empirical 90% prediction intervals achieve 90.3%, 91.5%, 93.6% and 90.5% holdout coverage respectively. These are marginal residual intervals, not guarantees of conditional coverage.

### Feature ablation — one-hour validation block

| Feature group | Features | MAE (MW) | Interpretation |
|---|---:|---:|---|
| Calendar only | 10 | 43.67 | Daily/weekly structure is useful but insufficient |
| Calendar + demand history | 25 | 14.25 | Lags provide the largest gain |
| + weather | 33 | **13.87** | Weather adds a modest 2.7% improvement |
| + market prices | 43 | 14.08 | Price features slightly worsen validation MAE |

The final demand feature set therefore uses calendar, demand history and weather, but excludes market-price features.

### Price-spike early warning — one-hour holdout

The final spike definition is **price > NZ$372.28/MWh**, the 95th percentile fitted on the training period only. Sensitivity analysis also tested the training 97.5th and 99th percentiles; those produced only 9 and 7 holdout events respectively. The 95th-percentile choice retained 20 holdout events while still representing unusually high training-period prices.

| Selected model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Holdout prevalence |
|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.140 | 0.300 | 0.190 | 0.950 | 0.108 | 0.246% |

At the validation-selected 0.675 decision cutoff the holdout confusion matrix is TN 8,075, FP 37, FN 14 and TP 6. PR-AUC is the primary ranking metric. The large prevalence change—from 8.99% in 2025 H1 to 0.25% in 2025 H2—is a material regime-shift limitation, not hidden by the ROC-AUC.

![Price-spike precision recall](reports/figures/spike_precision_recall.png)

## Error analysis

The one-hour model's overall holdout MAE is 17.20 MW. Error rises in operationally harder slices:

| Segment | Observations | MAE (MW) | 95th percentile absolute error (MW) |
|---|---:|---:|---:|
| All | 8,130 | 17.20 | 46.85 |
| Peak hours | 2,034 | 21.51 | 58.54 |
| Winter | 2,952 | 19.13 | 54.26 |
| Temperature ≤ 10°C | 854 | 20.61 | 62.29 |
| Demand above training 95th percentile | 602 | 27.57 | 74.23 |

Weekends (15.15 MW) and public holidays (16.89 MW) are not the worst segments. High-demand periods are the clearest weakness. For spike prediction, the holdout contains 14 false negatives and 37 false positives at the frozen cutoff; this supports treating the score as risk triage, not a deterministic alert.

![Error by hour](reports/figures/error_by_hour.png)

## Explainability

Permutation importance identifies current demand, recent demand change and target time-of-day encodings as the strongest one-hour demand predictors. For the spike model, recent demand change, recent/daily price lags, apparent temperature, temperature change and the 7-day rolling demand level rank highest.

The dashboard also provides a per-prediction one-feature sensitivity view relative to training medians. These are model explanations—not causal claims.

![Demand feature importance](reports/figures/demand_feature_importance.png)

## Dashboard

The Streamlit app is artifact-driven and does not train on startup. It provides:

- a historical forecast explorer for all four horizons;
- actual demand, predicted demand and empirical interval;
- one-hour price-spike ranking score and the validation-selected alert cutoff;
- global permutation importance and local sensitivity;
- interactive demand, temperature and price analysis;
- saved holdout model-performance tables.

```bash
streamlit run app/streamlit_app.py
```

For Streamlit Community Cloud, set the entry point to `app/streamlit_app.py`; the demo requires no secrets or external API calls at runtime.

## How to run

Python 3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.pipeline data
python -m src.pipeline features
python -m src.pipeline train
python -m src.pipeline report
python -m pytest -q
streamlit run app/streamlit_app.py
```

Or run the complete pipeline with `make all`. A normal laptop CPU is sufficient; a GPU is neither used nor required.

## Repository structure

```text
app/                    Streamlit dashboard
config/                 Central YAML configuration
data/raw/               Cached downloads (Git-ignored)
data/interim/           Parsed sources (Git-ignored)
data/processed/         Compact dashboard and prediction artifacts
docs/                   Data-source decisions
models/                 Saved final estimators
notebooks/              Focused exploration notebooks
reports/figures/        Generated publication-ready charts
src/ingestion/          EMI and Open-Meteo clients
src/preprocessing/      Validation, DST conversion and alignment
src/features/           Leakage-safe feature construction
src/models/             Baselines, training, metrics and error analysis
src/visualization/      Reproducible figure generation
tests/                  Unit and integration tests
```

## Limitations

- UNI is a broad zone; one Auckland weather point cannot represent its full spatial variation.
- Open-Meteo observations are used for historical evaluation. A truly operational system should train and backtest against archived weather forecasts.
- EMI regional demand can use final-pricing demand as a proxy where reconciled volumes are not yet available.
- Missing demand values propagate through strict 7-day rolling features, reducing eligible holdout rows.
- Spike prevalence changed sharply across 2025. Probability calibration and the precision/recall trade-off may not transfer to another price regime.
- Generation outages, hydro storage, transmission constraints and detailed generation mix are not included.
- Empirical prediction intervals are based on historical residuals and are not adaptive to each market condition.

## Future work

- add archived weather forecasts and rolling-origin retraining;
- incorporate hydro storage, generation availability and transmission constraints;
- add probability recalibration and drift monitoring for spike risk;
- expand weather coverage and build hierarchical forecasts across NZ zones;
- evaluate conformal intervals conditional on season and demand level.

## Reproducibility

V1 configuration is in [`config/config.yaml`](config/config.yaml). Automated tests cover EMI timestamp parsing, DST transitions, lag/rolling leakage, schema validation, spike-threshold fitting and an end-to-end sample prediction.

All numbers and figures in this README were generated by the checked-in pipeline artifacts; no result is a placeholder.
