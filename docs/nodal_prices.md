# One-hour price forecasts: can ML correct the official PRSS schedule?

**Keep the unadjusted schedule for mean absolute error (MAE).** Neither correction
lowered full-year MAE at any of the three nodes. Boosting did slightly reduce
root mean squared error (RMSE), which gives large misses more weight. This is a
continuous price target, distinct from [ranking and alerting](nodal_study.md).

| Paired sample | Node-periods | PRSS MAE / RMSE | Ridge MAE / RMSE | Boosting MAE / RMSE |
| --- | ---: | ---: | ---: | ---: |
| All nodes | 52,497 | 14.875 / 54.407 | 17.186 / 54.458 | 15.035 / 54.198 |
| OTA2201 | 17,499 | 17.143 / 63.048 | 19.602 / 63.058 | 17.220 / 62.790 |
| HAY2201 | 17,499 | 15.516 / 54.605 | 17.513 / 54.561 | 15.606 / 54.377 |
| BEN2201 | 17,499 | 11.966 / 43.858 | 14.443 / 44.086 | 12.279 / 43.736 |
| Realised spikes, all nodes | 6,117 | 35.452 / 146.507 | 37.417 / 146.735 | 35.075 / 146.149 |

Errors are NZD/MWh. Across all nodes, boosting minus PRSS had MAE difference
+0.160 [−0.048, +0.376] and RMSE difference −0.209 [−0.490, −0.064].
On spikes the MAE difference was −0.377 [−1.002, +0.092]. The spike slice
uses realised prices above the issue-time local P95 and is **only an evaluation
slice**. It cannot be used to choose a forecaster before settlement.

## Design

Use the same [frozen replay](../data/snapshots/nodal_replay.csv.gz) and
[eligibility rules](nodal_study.md) from December 2025 through November 2026.
At 60 minutes before target start, require a PRSS timestamp plus 10 minutes
no later than issue. There are 63 unmatched node-periods out of 52,560.
The publication lag and seven-day maturity after settlement period end are
assumptions, not verified receipt times. The price threshold uses 28 days of
mature labels. Refit per node at the first issue for each local target month
using only mature pairs from October 2025 onward.

Predict final price minus PRSS with the same issue-time features as the
classifiers, then add back PRSS without clipping. Ridge uses training medians,
missing indicators and standardisation with alpha 10. The histogram gradient
booster fits absolute error for 60 iterations, 15 leaves, minimum leaf size 40,
learning rate 0.05, L2 1 and no early stopping. Neither sees eventual test
labels when predicting. This is retrospective, not an untouched prospective test.

The [scores](../reports/nodal_prices.csv) show model minus PRSS differences.
The lo/hi columns are paired 95% percentile bounds on **differences** from
1,000 circular seven-day block resamples of NZ target dates (seed 2026).
Draws share dates across methods and nodes, keeping zero-spike dates; recompute
RMSE after aggregating squared error in each draw. These are descriptive bounds
conditional on the fitted predictions, without refitting or multiple-test adjustment.
The [ledger](../reports/nodal_prices_predictions.csv.gz) includes forecasts,
observations, model-fit times and the last training target for each prediction.

Reproduce offline from the project root:

```bash
python -m src.models.nodal_prices
python -m pytest -q tests/test_nodal_prices.py
```
