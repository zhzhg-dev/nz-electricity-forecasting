# Compare an external UNI demand forecast

**No external performance claim.** This opt-in audit needs a comparable,
licensed historical forecast archive with contemporaneous receipt evidence.
The repository contains no such provider feed. Do not substitute electricity
prices, national or GXP demand, retrospective vendor hindcasts, or actual load.
[Five-zone validation](v5_hierarchy.md) checks observations, not forecasts.

## Input contract

Prepare a private UTF-8 CSV with exactly this header:

```csv
provider,scope,unit,period_minutes,measure,target_start_utc,provider_issue_utc,published_utc,first_received_utc,version,source_sha256,forecast_mw
```

- One provider per file. Its name must match the command line. Provider and
  version identifiers start with an ASCII letter or digit and may contain
  letters, digits, spaces and `._ :+-` (128 characters maximum).
- Confirm the forecast really targets Upper North Island, under the same
  aggregation and loss definitions as the [EMI Demand Trends](https://www.emi.ea.govt.nz/Wholesale/Reports/W_GD_C)
  zone. Require `W_GD_C:ZONE:UNI`, `MW`, `30`, `interval_mean` in the four
  descriptor fields. Forecast MW must be finite and nonnegative.
- All instants are ISO 8601 UTC, with seconds and explicit `Z` or `+00:00`.
  Targets must be starts of completed half-hours. Preserve issue, publication and **first actual
  receipt** separately, with issue ≤ publication ≤ receipt ≤ now and issue
  strictly before the target. A download today is not a receipt last winter.
- Record the actual source payload's lowercase SHA-256 digest per row.
  Retain the original payload and receipts securely. Format and chronology
  checks cannot authenticate the vendor, the digest's source, receipt times,
  rights or semantic equivalence. Review these independently before use.
- Keep all revisions. Exact repeats count once. Conflicting records for a
  target/issue/version or ambiguous same-publication ties abort the import.
  A distinct revision needs a new version **and** publication instant.

## Run privately

Use a fresh output directory under the ignored `data/interim/` tree.
Do not commit licensed files. The importer does not contact the provider.

```sh
python -m src.v5.benchmark data/interim/provider.csv --provider "Provider name" --output data/interim/benchmark-review
python -m pytest -q tests/test_v5_benchmark.py
```

The [primary replay](../reports/v5_primary.csv.gz) fixes 16,008 nominal
6 h issues with five half-hours hidden. Its two source windows each stop
before a target would cross the end boundary. Lock the comparison at
**nominal issue minus five minutes**: for a nominal 13:00 issue predicting
19:00–19:30, a version first received at 12:55 is eligible, 12:55:01 is late.
Select the most recent eligible provider issue and then its latest eligible
publication. Provider lead can be longer than six hours: this tests what was
available by a common decision time, not equal inputs or identical model age.
In particular, the 150-minute V5 input gap is simulated; its historical labels
may be revised. It is not a prospective comparison of delivered products.

`targets.csv.gz` retains every scheduled target as paired, late-only or
missing. `summary.json` records both input hashes, coverage, version counts
and matched point errors. Negative MAE differences favor V5. A partial
archive scores only the matched subset and can disproportionately omit
outages or peaks. The 95% paired seven-day block interval is emitted only
on complete coverage. No pairs means no scores. No result promotes a model.
