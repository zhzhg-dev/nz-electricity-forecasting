# Do other NZ regions help forecast Upper North Island demand?

On two historical development folds, a small **UNI-only multi-output neural network** produced the lowest Upper North Island (UNI) mean absolute error at 1, 6 and 24 hours. Training the same network on all five zones did not improve any of those six comparisons. The result is a reason to evaluate a local neural challenger on fresh data, not a reason to replace the published probabilistic forecast.

## Matched results

Mean absolute error in MW; lower is better. Each row scores the same UNI forecast origins across all four models.

| NZ development fold | Horizon | UNI HistGB | Five-zone HistGB | UNI MLP | Five-zone MLP |
|---|---:|---:|---:|---:|---:|
| 2024 H2 · 8,158 origins | 1 h | 24.76 | 26.02 | **22.65** | 23.30 |
| | 6 h | 48.36 | 43.39 | **36.61** | 37.59 |
| | 24 h | 49.25 | 46.27 | **42.57** | 43.53 |
| 2025 H1 · 8,464 origins | 1 h | 20.58 | 21.65 | **19.77** | 20.69 |
| | 6 h | 36.60 | 35.66 | **30.49** | 32.37 |
| | 24 h | 36.93 | 36.84 | **33.69** | 35.10 |

The largest local neural gain over the local tree model was at 6 hours: **11.76 MW** in 2024 H2 and **6.11 MW** in 2025 H1. For the tree model, pooling helped at 6 and 24 hours in both folds but cost roughly 1 MW at 1 hour. The neural model favoured local training throughout. MAE and RMSE at full precision, training counts, and the source fingerprint are in [the score table](../reports/regional_study.csv).

## What the comparison isolates

- **Data and clock.** Each series is a half-hour regional mean MW load from the Electricity Authority EMI historical demand extract. Rows represent UNI, CNI, LNI, USI or LSI. At issue time *t* we assume demand for the half hour ending at *t* is available. A forecast labelled *h* predicts mean MW for the half hour **starting** at *t + h*. Historical final values do not establish real-time publication delays or revision history.
- **Same information at prediction time.** Both models use own-region lagged demand, rolling means, demand at the target instant one elapsed week ago, target-local time/weekend/NZ holiday flags, the issue's annual cycle and a zone identifier. Exact weekly lags use elapsed UTC time, which is not always the same local clock slot near daylight-saving changes. No observed future weather, prices, or other zones' simultaneous readings are features. Pooling means *sharing training examples*, not adding cross-region sensor inputs at inference.
- **Fold isolation.** At each fold boundary (midnight Auckland time), means and standard deviations for each zone use only load periods already completed. Only training examples whose **longest** target has finished enter model fitting. Evaluation starts at the boundary; all three target periods must finish by the next boundary. Missing predictors or targets exclude the entire origin for all contenders. Evolving historical load is used at each new forecast origin; model weights and scalers stay frozen for that fold.
- **Models and budget.** HistGB fits three separate squared-error histogram gradient boosting regressors, each with 100 boosting iterations and up to 31 leaves. The neural network shares two ReLU layers (48, 24 units) and emits three load forecasts in one pass. Adam runs for 20 epochs with approximately 96 updates per epoch in either panel; the pooled run has larger batches and sees more rows. Models use one fixed seed and no early stopping or validation selection. CPU native threads are limited to two. This compares two reproducible forecasting approaches, not architecture alone: the MLP also shares information across horizons.

## What not to infer

These are point-forecast development results on UNI, **not** a test of predictive intervals, live trading, all-region performance, or statistical significance. The two expanding training windows overlap and nearby forecasts share observations. More pooled records do not provide five independent replications. In particular, this study neither uses 2025 H2 to select its model nor establishes its performance on the dashboard's frozen replay. A sensible confirmation is to freeze the candidate and compare paired forecast losses on new dates, across multiple seeds, including high-load and seasonal subsets.

## Reproduce

With the repository dependencies installed, these commands run **offline in a clean checkout**:

```sh
python -m src.models.regional_study
python -m pytest -q tests/test_regional_study.py
```

The default input is the [pinned five-zone load panel](../data/snapshots/five_zone_demand_2023_2025.csv.gz): one ordered UTC half-hour per row and one MW column per zone, with missing values retained. Its [manifest](../data/snapshots/five_zone_demand_2023_2025.csv.manifest.json) records the original EMI URL, retrieval time, raw and normalized SHA-256 digests, counts, units and dates. The reader checks the compressed file digest, slot grid and per-zone missing counts before training. Numbers round-trip to the original parsed load without smoothing or rounding. The score table's `source_sha256` identifies the **raw** EMI export (`d2937be167c0d5e407ca620e5dbfafa8c3ddb450831e50df9c04225aca0c2157`), whether you fit from the normalized or raw file.

To compare a different source, run `python -m src.models.regional_study --input path/to/emi_demand.csv --output reports/alternative.csv`. To rebuild an archival panel from an original EMI CSV and its adjacent `.csv.metadata.json` download receipt, run `python -m src.models.regional_study --freeze-source path/to/emi_demand.csv --snapshot-output path/to/five_zone_demand.csv.gz`. A fresh export can differ, including changes to the provider's metadata header. The raw loader and NZ clock helpers are shared with the [as-of demand pipeline](../src/models/demand_v2.py).
