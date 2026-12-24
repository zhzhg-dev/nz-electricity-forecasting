# Forecast case study

[Open the case study](https://zhzhg-dev.github.io/nz-electricity-forecasting/).
This is the public, static front door to the [analyst dashboard](https://nz-electricity-forecasting.streamlit.app/).
The local trial is separate. No model server, payment details, external JavaScript,
third-party fonts or API keys are needed to view the case study.

## A two-minute walkthrough

1. Start on **1 July**. The morning peak reached 2,140 MW. Compare
   **Seasonal baseline** with N-HiTS. Hover for a preview, tap a point
   or use the arrow keys to pin it. The inspector shows forecasts for
   that half-hour. Mean absolute error below the chart covers the day.
2. Switch to [3 June at 18:00](https://zhzhg-dev.github.io/nz-electricity-forecasting/?day=2026-06-03&slot=36#forecast).
   Demand reached 1,836 MW.
   [Change the threshold](https://zhzhg-dev.github.io/nz-electricity-forecasting/#warnings)
   from 20% to 10%. This is a separate probability model, not a threshold
   on the N-HiTS point forecast. Over the full replay, detection increases
   from 121 to 132 starts but false alarms increase from 379 to 609 half-hours.
3. **6 August** illustrates why one day can change a price-weighted result.
   In [Exposure](https://nz-electricity-forecasting.streamlit.app/?view=exposure),
   expand “Does the result depend on one day?” to remove that date.
   The remaining difference is still NZ$17,819 in the synthetic 1% example.
   These are [historical proxies, not earnings](v6_exposure.md).
4. Under [Delays](https://zhzhg-dev.github.io/nz-electricity-forecasting/?signal=bias100&gap=9#signal),
   compare a signal that reads 100 MW too high with random noise (σ = 50 MW).
   At a nine-hour delay, the six-hour MAE rises from 43.01 to 44.75 MW in
   the first case and falls to 41.72 MW in the second. Select any delay to
   inspect the comparison. **Download CSV** exports all six rows for that
   scenario. These 16,020 matched simulated issues are distinct from the
   16,008 forecast targets above and do not measure a live sensor.

## Explore beyond the examples

The date picker spans all 334 local dates. **Copy link** shares the day,
zero-based half-hour index (defaults to the day's observed peak), baseline
visibility and warning threshold. The warning panel always uses 3 June
as its worked example. Its counts cover all 16,008 targets. The inspector
shows the selected interval's dynamic risk for the same threshold.

**Copy scenario** points to `#signal` and preserves the forecast controls.
The `signal` parameter accepts `noise50`, `noise100`, `bias100` and `oracle`;
`gap` accepts 4, 6, 9, 12, 15 and 18 hours. Defaults (noise50 and 9 hours)
can be omitted. Offline, scenario selection and CSV export still work;
link sharing is hidden.

The public archive is ordered by elapsed time. A row contains local minute,
UTC offset in hours, actual MW, N-HiTS MW, seasonal MW, dynamic probability
and a high-load start flag. Forecasts are rounded to 0.01 MW for export.
On 5 April there are 50 periods; on 27 September, 46. The two evaluation
windows both omit the first six hours (1 January and 1 November). No
values are inserted to force a regular daily shape.

## Reproduce and publish

From the repository root with Python 3.12:

```sh
python scripts/build_showcase.py --check
node --test tests/showcase.test.cjs
python scripts/export_showcase.py --output ../outputs/Forecast-demo.html
python -m http.server 8784 --bind 127.0.0.1 --directory showcase
```

Open http://127.0.0.1:8784/ or double-click the offline export. Its data
and artwork are embedded; links to GitHub and Streamlit still need internet.
The generator uses Pacific/Auckland time zone data (on Windows, use the
project environment or install tzdata). To intentionally refresh the JSON after
changing the published studies, run `python scripts/build_showcase.py`
without `--check`, reconcile the text and run `python -m pytest -q tests/test_showcase.py`.
Inputs are the four published V6 summaries and prediction archives plus
selected numeric fields from `reports/nowcast_sensitivity.csv`.
No local ledger, reading, URL or private replay result enters the build.
The example days are illustrative, not an independent evaluation set.
The three metrics use different comparisons; see the [experiment record](v6.md).

The [Pages workflow](../.github/workflows/pages.yml) checks the snapshot
and uploads only the nine public files on relevant pushes to main.
The [staging script](../scripts/stage_showcase.py) adds content-based
cache keys to resource URLs in the deployment copy. New data invalidates
the script that requests it. Shared scenario URLs do not change, and the
offline export still uses the unmodified sources.
GitHub Pages uses GitHub Actions as its source. The harbour scene was
drawn for this project. Manrope is bundled under the
[SIL Open Font License](../showcase/Manrope-OFL.txt).
