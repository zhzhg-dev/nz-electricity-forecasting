# Forecast case study

[Open the case study](https://zhzhg-dev.github.io/nz-electricity-forecasting/).
This is the public, static front door to the [analyst dashboard](https://nz-electricity-forecasting.streamlit.app/).
The local trial is separate. No model server, payment details, external JavaScript,
third-party fonts or API keys are needed to view the case study.

## A two-minute walkthrough

1. Start on **1 July**. The morning peak reached 2,140 MW. Turn on
   **Seasonal baseline**, then compare it with N-HiTS. Move the pointer,
   tap a point, or focus the plot and use the arrow keys. An accessible
   table includes every period. Each forecast has a six-hour lead.
2. Switch to **3 June**. Demand reached 1,836 MW at 18:00 NZST.
   [Change the threshold](https://zhzhg-dev.github.io/nz-electricity-forecasting/#warnings)
   from 20% to 10%. This is a separate probability model, not a threshold
   on the N-HiTS point forecast. Over the full replay, detection increases
   from 121 to 132 starts but false alarms increase from 379 to 609 half-hours.
3. **6 August** illustrates why one day can change a price-weighted result.
   In [Exposure](https://nz-electricity-forecasting.streamlit.app/?view=exposure),
   expand “Does the result depend on one day?” to remove that date.
   The remaining difference is still NZ$17,819 in the synthetic 1% example.
   These are [historical proxies, not earnings](v6_exposure.md).

## Reproduce and publish

From the repository root with Python 3.12:

```sh
python scripts/build_showcase.py --check
python -m http.server 8784 --bind 127.0.0.1 --directory showcase
```

Open http://127.0.0.1:8784/. To intentionally refresh the JSON after
changing the published studies, run `python scripts/build_showcase.py`
without `--check`, reconcile the text and run `python -m pytest -q tests/test_showcase.py`.
The only inputs are four published V6 summaries and prediction archives.
The example days are illustrative, not an independent evaluation set.
The three metrics use different comparisons; see the [experiment record](v6.md).

The [Pages workflow](../.github/workflows/pages.yml) checks the snapshot
and uploads only the eight public files on relevant pushes to main.
GitHub Pages uses GitHub Actions as its source. The harbour scene was
drawn for this project. Manrope is bundled under the
[SIL Open Font License](../showcase/Manrope-OFL.txt).
