# How large are load mismatches when electricity is expensive?

The six-hour weather specialist reduced **gross price-weighted mismatch by
9.35%** relative to its no-weather control on the matched January–November
2026 calendar. The reduction was NZ$22,696 for a synthetic 1% share of
Upper North Island (UNI) load. This is a retrospective exposure proxy,
**not savings, a settlement bill, a trade or a profit forecast**.

[Scores](../reports/v6_exposure.csv) · [Half-hour ledger](../reports/v6_exposure_predictions.csv.gz)
· [Provenance](../reports/v6_exposure.json) · [Computation](../src/v6/exposure.py)

## Matched design

All six frozen forecast series face the same targets, actuals and
settlements. The primary comparison is **weather minus dry**: the same
specialist with and without temperature forecasts, assuming availability
eight hours after initialization. Other model contrasts and NZ winter
(June–August) are diagnostics, not a search for a new winner. The 2026
calendar has previously been studied. This is not a fresh holdout.

- Demand: [V5 primary](v5_product.md) and [weather](v5_weather.md) replays,
  UNI, six hours from nominal issue to half-hour start, five trailing
  half-hours withheld. The forecast panels must agree on every issue, target
  and observed MW, and on shared V4 point predictions. The cutoff precedes
  nominal issue by five minutes; model-specific timing assumptions still apply.
- Price: Ōtāhuhu (OTA2201), final NZD/MWh only, from the
  [pinned nodal archive](../data/snapshots/nodal_sources.json) derived from
  [Electricity Authority final prices](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/dispatch-and-pricing/final-energy-prices/).
  Price is attached **after** forecasts have been fixed. The one-hour
  PRSS forecast, its availability and its issue time are not used here.
- Join on exact UTC target start, one-to-one. No local-clock duplicate,
  interpolation, null-price substitution or alternative-node fallback.
  All **16,008 / 16,008** scheduled cases matched, including **4,416 / 4,416**
  winter cases. Scheduled means the original two V5 replay windows, not
  every January–November slot: the first six target hours of January and
  November are excluded by their within-window horizon rule.
- Pair the per-slot deltas, then use the shared seven-day circular block
  bootstrap on NZ calendar days (2,000 draws; seed 20261214). Multiply
  the slot-weighted mean in each draw by the original matched count.
  The 2.5th and 97.5th percentiles are descriptive total-equivalent
  ranges, not independent half-hour trials or guaranteed future limits.

## Units and interpretation

Assume an unhedged synthetic book that tracks exactly **1%** of regional
demand and a single price node. No customer portfolio or contract is used.

```text
signed volume (MWh) = (forecast MW − observed MW) × 0.01 × 0.5 hours
gross exposure (NZD) = sum of |signed volume| × |final price in NZD/MWh|
```

For example, a 20 MW overestimate at NZ$50/MWh marks 0.1 MWh, or NZ$5.
An equally large underestimate at a negative price also counts as NZ$5.
This convention measures size rather than signed cash flows. It does not
net errors across intervals, model incremental imbalance spreads, price
impact, bilateral hedges, losses, tariffs or any operational response.
Procurement savings would require a distinct counterfactual decision,
contract terms, and separate advance and balancing prices.

## Results

| Jan–Nov 2026 | Regional MAE, MW | Net MWh | Absolute MWh | Gross NZD | NZD per actual MWh | Top-price share |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal | 72.95 | −320 | 5,839 | 418,855 | 3.76 | 11.70% |
| V4 CatBoost | 42.67 | −230 | 3,415 | 246,021 | 2.21 | 8.25% |
| V5 profile | 43.64 | −148 | 3,493 | 256,129 | 2.30 | 9.28% |
| N-HiTS | 38.18 | −251 | 3,056 | 220,918 | 1.98 | 10.03% |
| Dry specialist | 41.46 | −258 | 3,318 | 242,766 | 2.18 | 8.94% |
| Weather specialist | 38.80 | −220 | 3,105 | 220,071 | 1.98 | 7.67% |

Net MWh is signed and negative for aggregate underprediction. NZD per
MWh divides gross exposure by 111,370.16 actual synthetic MWh, not
unplanned volume. The top-price share uses the 161 largest absolute
prices (top 1%, rounded up, ties in UTC order) of the full matched
calendar. The same mask is retained for winter. This retrospective
ranking is never an input or an alert.

The primary paired difference was **−NZ$22,696** (95% range −42,082 to
−9,557). Winter accounted for **−NZ$17,466** (−33,329 to −6,758)
of that difference: 77,543 versus 95,009. Winter is a subset, not
independent replication. The lowest MAE belonged to N-HiTS. The near tie
on gross exposure does not establish weather superiority over N-HiTS.
No model promotion follows from these marks.

## Reproduce offline

From the repository root after installing the project dependencies:

```sh
python -m src.v6.exposure
python -m pytest -q tests/test_v6_exposure.py
```

The manifest hashes the compact price archive, both forecast sources
and the compressed result. Tests also recompute all model totals and
ranges, vary settlement values with predictions held fixed, and exercise
negative, missing and duplicate price cases.

## Exploratory concentration checks

After inspecting the cumulative curve, we checked how much one date or a
few high-price periods drove the result. At the 1% synthetic portfolio
share, the weather specialist had a lower proxy on 218 of 334 NZ dates.
Removing its single strongest date (6 August) changes weather minus dry
from −NZ$22,696 to −NZ$17,819. Separately, omitting the 161 largest
absolute-price half-hours over the full panel leaves −NZ$17,877. These
checks are post hoc and are not independent replications. In the dashboard,
expand **Does the result depend on one day?** to recompute the comparisons
for the selected window. The full-calendar price mask stays fixed.
