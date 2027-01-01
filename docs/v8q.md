# Does forecast temperature help through two New Zealand winters?

**Yes in historical replay.** Adding forecast temperatures reduced six-hour
load MAE by **11.21%** over 30,585 matched half-hours and **17.85%** over
two winters. The proposed asymmetric interval correction did **not** meet
the upgrade criterion. The operational model, dashboard and alerts are unchanged.

## Weather versus a matched no-weather model

Q100 and Q101 have the same civil-week load predictors, annual base, monthly
training keys and model settings. Q101 adds eight temperature features.
Numbers are MW; negative differences favour weather. The last column gives
the paired 95% range for the change in absolute error, with 7-day blocks.

| NZ target dates | n | Q100 | Q101 | Difference | Reduction | Range (MW) |
|---|---:|---:|---:|---:|---:|---:|
| Jan–Nov 2025 | 14,565 | 40.42 | 36.03 | −4.39 | 10.85% | [−6.28, −2.74] |
| Jan–Nov 2026 | 16,020 | 42.60 | 37.69 | −4.90 | 11.51% | [−7.03, −3.30] |
| Both periods | 30,585 | 41.56 | 36.90 | −4.66 | 11.21% | [−6.16, −3.50] |
| Jun–Aug 2025 | 4,416 | 61.19 | 50.82 | −10.37 | 16.95% | [−13.03, −7.67] |
| Jun–Aug 2026 | 4,416 | 60.03 | 48.75 | −11.27 | 18.78% | [−16.60, −7.44] |
| Both winters | 8,832 | 60.61 | 49.79 | −10.82 | 17.85% | [−13.81, −8.46] |

The 14-day sensitivity ranges were [−6.55, −3.37] overall and [−14.24,
−8.53] in winter. Assuming weather arrives **12 hours** after initialization
instead of 8, the winter gain remains 10.77 MW (17.79%). Both winters
improved, the pooled winter gain exceeded the project's 2% threshold and
both scenarios had complete weather on eligible evaluation rows.
[H2 criteria](../reports/v8q/decision.csv) · [All contrasts](../reports/v8q/contrasts.csv).

### What survives a stronger comparison?

* On the same rows, leaving the annual tree D10 alone yields **41.19 MW**.
  Adding a dry quantile layer makes it worse by 0.37 MW. Adding weather
  beats D10 by 4.29 MW (10.41%). The extra information matters more here
  than the second model alone. [Tree comparison](../reports/v8q/baseline.csv).
* All four matched weather additions improved MAE (10.84–11.63%). With weather,
  removing the extra civil predictors gives 36.81 MW (Q001). The Q101−Q001
  gap is +0.095 MW, range [−0.382, +0.520]. This is not evidence that more
  features help. The next independent comparison should include Q001.
* Weather helped in 18 of 22 months, not all of them. Regressions: January
  2025 (+17.16 MW but just **23** eligible targets), February 2025 (+3.45),
  March 2025 (+1.32), November 2026 (+0.27). [Monthly scores](../reports/v8q/scores.csv).
* Across 32,040 scheduled targets per scenario, 30,586 received a quantile
  forecast; 1,454 lacked adequate demand history and used the same weekly
  fallback. There were 14 missing actuals, including one on a quantile row.
  With fallback included, the 32,026 labelled slots give **44.23 → 39.78 MW**
  (10.06%). No interval is invented for fallback points.
  [Routing](../reports/v8q/coverage.csv) · [Strategy scores](../reports/v8q/strategy.csv).

## Can separate tail corrections fix uncertainty?

The median stays fixed at Q101. Evaluate from 1 April 00:00 NZ **issue**
each year to the final November target after warming up independently on
January–March data. Of 23,400 planned rows, one had no interval and another
had no label. The 23,398 valid rows yield:

| Method | 90% coverage | Width (MW) | IS90 ↓ | Above upper bound |
|---|---:|---:|---:|---:|
| I0 · raw | 85.95% | 152.53 | 225.91 | 7.60% |
| I1 · grouped symmetric, 28 days | 89.53% | 169.52 | 225.50 | 5.89% |
| I2 · grouped separate tails, 28 days | 89.76% | 172.12 | 226.52 | 5.36% |
| I3 · pooled symmetric, 90 days | 89.37% | 166.37 | 223.92 | 5.89% |

IS90 adds a penalty of 20 times the distance outside the band to its width.
I2 widened the interval by 1.53% versus I1. Its score **worsened 0.45%**
instead of improving 2% (I2−I1 +1.02 MW; 7-day range [−0.38, +2.93]).
It reduced upper misses but increased lower misses. The worst month for
both was April 2025: 81.05% coverage for I1 and 81.19% for I2. I3 has the
lowest pooled point estimate but was not the designated comparison.
[H3 decision](../reports/v8q/interval_decision.csv) · [Slices](../reports/v8q/interval_scores.csv)
· [Differences](../reports/v8q/interval_contrasts.csv).

## How the comparison works

* **Schedule:** Upper North Island demand, MW per half-hour. The most recent
  12 hours of readings are hidden. The target starts 6 hours after issue.
  Each year starts at 00:00 NZ on 1 January, stopping before the first December
  target. December predictions still supply out-of-time history to later fits.
  The study does not test whether gains increase with the length of the gap.
* **Fixed design:** the [original plan](v8/experiments.json) names Q101 vs
  Q100 as H2. The three digits toggle Auckland civil-week features, a solar
  calendar and forecast temperature. All eight combinations use the same
  rows, even the dry controls. The 12-hour weather lag sensitivity retrains
  just Q100 and Q101 with that lag. Neither scenario uses observed weather.
* **No in-sample stacking:** each Q arm estimates the residual from its own
  [annual D model](v8.md), fit strictly before the prediction year. We reproduced
  all four underlying D predictions on the original 48,108 issues, then included
  the 2024 and 2025 year-end history. The 2024 estimates train the correction;
  evaluation uses only Jan–Nov 2025 and 2026, both previously seen in research.
* **Rolling fits:** at each issue-month boundary, include only past targets
  ending at least 7 days before the boundary minus 5 minutes. Require 1,344
  eligible rows on 28 or more target dates. CatBoost jointly fits the 5th,
  50th and 95th percentiles (100 depth-5 trees; learning rate 0.08; L2 5;
  seed 7103). Sort crossed predictions within each row and floor at zero.
  [Monthly cutoffs, sample sizes and crossing counts](../reports/v8q/folds.csv).
* **Intervals:** at NZ midnight minus five minutes, use original Q101 misses
  on target ends at least 168 hours old in the previous 28 or 90 elapsed
  days. Split on predicted median ≥1,652.4 MW. Below 96 observations use the
  pooled sample (349 forecasts per grouped arm); if the pool is too small,
  retain raw limits. Use nonnegative expansion by the empirical rank
  ceil((n+1)p): p=0.90 on the larger signed miss or p=0.95 per tail.
  Worst-month comparisons require 500 scored points.
* **Dependence:** pair by UTC target; resample contiguous blocks of local
  target days within year and observed runs (5,000 draws, seed 80128).
  Weight by half-hour count. Ranges reflect historical variability given
  these fitted models, not model selection or the variability of future
  winters. Two winters are not thousands of independent seasonal replications.

## Weather provenance and limits

[ECMWF IFS via Open-Meteo](https://open-meteo.com/en/docs/single-runs-api),
[attribution](https://open-meteo.com/en/licence), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [extension](../data/snapshots/v8/ifs_manifest.json) normalizes two-site
hourly 2 m forecasts to UTC and Celsius. Out of [570 scheduled daily runs](../data/snapshots/v8/ifs_runs.csv),
10–13 March 2024 were explicitly unavailable. The remaining 566 provided
108,672 values through 30 September 2025. The original 426 runs retain 46
missing cells. No observations, newer runs or imputed temperatures replace
missing inputs. Only the required hours determine eligibility.

Use the last scheduled 00 UTC initialization available by issue minus five
minutes. Sample Auckland and Whangārei at the target hour, five prior
hours, and same-lead 1/7-day analogs. Build two site temperatures, spread,
heating degree hours, cold tail, cooling and two heating differences.

**Not an as-issued operational test.** The provider describes the early
archive as IFS 49R1 hindcasts, with 50R1 from 12 May 2026 at 06 UTC.
We check the requested model, grid and first valid hour; the API does not
independently confirm the model ID or historical receipt. Both weather
latencies are assumptions. Demand snapshots also lack actual receipt times.
Free API access is for [non-commercial use](https://open-meteo.com/en/terms);
a production data agreement is a separate decision.

## Reproduce

With Python 3.12, from the repository root:

```sh
python -m pip install -r requirements-v4.txt
python -m pytest -q tests/test_v8_qartifacts.py tests/test_v8_qarchive.py
python -m src.v8.qstudy --verify reports/v8q
```

After dependency installation these commands are offline. The last one
refits 12 annual trees and 220 monthly quantile models and compares ten
tables. See [input hashes and versions](../reports/v8q/manifest.json).
For a private audit use `--output ../q-audit --ledger` in place of
`--verify reports/v8q` with a new output directory. No raw API responses
or per-issue predictions are needed in Git. Network collection is opt-in:
[archive code](../src/v8/qarchive.py). New responses may differ.

Methods: [Kassis, Agarwal, He, Patel & Brueckner (2026), Scientific Agent Skills:
A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065)
(v2), used for experimental design and evidence review only.
