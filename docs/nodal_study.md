# Can a better price ranking deliver better one-hour alerts?

[Metrics and refit cutoffs](../reports/nodal_study.json) · [Decision ledger](../reports/nodal_study_predictions.csv.gz) · [Replay inputs](../data/snapshots/nodal_replay.csv.gz) · [444 source URLs and checksums](../data/snapshots/nodal_sources.json)

**Not in this replay.** Subtracting a trailing local price threshold from the official PRSS forecast gave the best pooled average precision (AP). Yet, when each method could issue at most three alerts per node in any seven days, the raw official forecast warned of more distinct onsets with fewer false alerts. Neither learned model beat both simple baselines. Even the best onset result was only 55 of 1,000. This is evidence against deploying this particular warning policy unattended.

## Results

The test covers every local trading day from 1 December 2025 to 30 November 2026 at Ōtāhuhu (OTA2201), Haywards (HAY2201) and Benmore (BEN2201). Of 52,560 node-periods with settlement labels, 52,497 had eligible forecasts (99.88%). There were 6,117 positives in both the full and matched grids; matched prevalence was 11.65%. The unit here is **one node and half-hour**, not a national event or the UNI regional series.

| Score | AP | Brier ↓ | Alerts | Positive periods hit | False alerts | Precision | Onsets warned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw official PRSS | 0.5135 | — | 202 | 163 | 39 | 80.7% | 55 |
| PRSS minus price threshold | 0.8098 | — | 191 | 122 | 69 | 63.9% | 34 |
| Logistic regression | 0.7486 | 0.0524 | 178 | 116 | 62 | 65.2% | 38 |
| Histogram gradient boosting | 0.7194 | 0.0552 | 223 | 139 | 84 | 62.3% | 38 |

AP uses every matched score, not just alerts. The cap is a maximum, not a quota. The operating policy accepts chronological exceedances, including several in a single long episode; a high AP does not guarantee an early warning. The no-skill AP reference is the positive fraction in the corresponding slice. No probability loss is assigned to prices or margins.

| NZ season | Matched / grid | Positive periods | Known onsets | Raw PRSS AP | Margin AP | Logistic AP | Boosting AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Summer (Dec–Feb) | 12,960 / 12,960 | 1,923 | 259 | 0.6374 | 0.8124 | 0.7372 | 0.7388 |
| Autumn (Mar–May) | 13,254 / 13,254 | 2,763 | 319 | 0.6747 | 0.9093 | 0.8600 | 0.8548 |
| Winter (Jun–Aug) | 13,230 / 13,248 | 766 | 203 | 0.5070 | 0.7354 | 0.7006 | 0.6794 |
| Spring (Sep–Nov) | 13,053 / 13,098 | 665 | 219 | 0.5172 | 0.5584 | 0.6114 | 0.5375 |

Winter raw PRSS alerts hit 46 periods with 9 false alerts and warned of 19 of 203 onsets. In spring, logistic regression ranked best, despite trailing the margin score on the full year. Each season is observed once; market regime, increasing training size and season cannot be separated. Nearby nodes can share shocks, so these observations are not independent replications. The JSON splits each result by node, season, and their intersection.

## Paired uncertainty

The [paired block bootstrap](../reports/nodal_study_uncertainty.csv) estimates differences **relative to raw PRSS**, not absolute scores. For the margin score, AP increased by 0.296 (95% percentile interval +0.130 to +0.498), while onset recall fell by 2.10 percentage points (−3.61 to −0.72) and false alerts rose by 30 (+4 to +61). For logistic regression, the false-alert difference of +23 had an interval spanning zero (−5 to +55).

Each of 1,000 draws samples circular seven-day blocks of NZ target dates, trimming to 365 days. All nodes and methods share each draw, including shorter and longer clock-change days. AP is recomputed using each date's multiplicity and grouped score ties. Counts and recall resample the decisions and onsets already recorded in chronological order. The intervals are descriptive, conditional on this year's fitted models and decisions. They do not simulate retraining, restore dependence beyond the blocks, adjust for multiple comparisons or establish next-year performance.

## Replay contract

1. For a trading period beginning at time T, issue at T − 60 minutes. Select the latest [PRSS](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/forecast-prices/prss/) run for that node and target whose run timestamp plus 10 minutes is no later than issue. Compute revision against the previous eligible run only. The lag approximates original availability, **not** receipt of the retrospective ZIP. Join in UTC; count elapsed half-hours from Pacific/Auckland midnight on 46/50-period days. Discard ambiguous, unoffset run times.
2. Define a positive as that node's [final energy price](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/dispatch-and-pricing/final-energy-prices/) strictly above the 95th percentile of the last 1,344 consecutive mature half-hours (28 elapsed days). Each price matures seven days after its period ends. At issue, the latest admissible price is thus for T − 7 days − 90 minutes. An incomplete history yields no level, not a filled value. This adapts to the past, **not** to the realised test prevalence, which can differ substantially from 5%.
3. Build price history from August 2025. Start model training in October. Refit independently per node at the first issue for each local target month, using all earlier matched labels mature at that issue. The two estimators see PRSS, revision, age, vintage count, local time sine/cosine, weekend, price threshold, margin and margin scaled by mature price standard deviation (floor 1 NZD/MWh). Imputation and standardisation for logistic regression are fitted on training data only. November 2025 supplies out-of-sample warm-up scores; monthly refits and score history continue through evaluation.
4. For every node and method, compare the current score strictly against the 99th percentile of **prior** scores over 28 elapsed days (at least 336 valid scores). Only accept if fewer than three alerts remain in the preceding open seven-day interval. No reset at month, season or daylight-saving boundaries. Missing forecasts cannot trigger an alert. A missing eventual label does not cancel an issued alert or free a slot.
5. Count an onset only when a positive immediately follows a known non-positive for that node. Include all such onsets, even through forecast outages. A warning counts once if an alert targets a positive period in that episode and is issued strictly before onset: the first slot gives 60 minutes' lead, the second 30 minutes. Attribute warnings to the onset's season; attribute period hits and false alarms to their own target. A final-slot onset has no second opportunity beyond the study end.

These are archive-based assumptions. Direct publication times and historical disputes are not reconstructed. Scores differ in definition, sample and policy from the [April single-node experiment](prss_benchmark.md); they are not an improvement percentage over it.

## Reproduce

Using Python 3.12 with the repository requirements, from the project root:

```bash
python -m src.models.nodal_study
python -m pytest -q tests/test_nodal_study.py
```

The default run verifies the compact input SHA-256 and needs no network. It rewrites the JSON, uncertainty CSV and compressed decision ledger. Tests reconcile the reported counts and scores, perturb unavailable labels, verify trading-period parsing and check the rolling cap. The input holds the selected run, price, revision, vintage count, age and settlement, not the full archive; testing a different publication lag requires rebuilding from the original files.

For an optional fresh rebuild, run `python -m src.ingestion.nodal_study --cache data/raw/nodal_study` first. This overwrites the input and manifest. It uses three connections and caches about 348 MB: 427 daily forecast archives and 17 settlement files. December 2025's [incomplete monthly object](https://emidatasets.blob.core.windows.net/publicdata/Datasets/Wholesale/DispatchAndPricing/FinalEnergyPrices/ByMonth/202512_FinalEnergyPrices_incomplete.csv) stopped on the 30th, so the [31 December daily file](https://emidatasets.blob.core.windows.net/publicdata/Datasets/Wholesale/DispatchAndPricing/FinalEnergyPrices/20251231_FinalEnergyPrices.csv) supplies the remaining periods without interpolation. Upstream objects can change or expire; use the checked-in replay for the published comparison.
