# Do the five zones add up?

The six-hour product displays three views of the same demand series.
A coherent forecast has no contradictory totals. This is a structural
requirement, not proof of greater predictive accuracy.

## Decision and results

For the simulated **150-minute gap**, eight independent models disagreed by
as much as **416.70 MW** on a parent-versus-children equation. Both coordinated
methods removed that discrepancy. The five-zone sum's MAE fell by **4.84 MW**
with MinT versus a direct model (paired 95% interval −6.33 to −3.33).
But MinT versus bottom-up changed MAE by only **−0.27 MW**
(−0.90 to +0.35). At UNI the difference from the base model was −0.08 MW
(−0.33 to +0.18). Use bottom-up as a simple coherent comparator; there is
no demonstrated need to replace the UNI service with this model.

| Derived total, 6 h | Targets | Independent MAE | Bottom-up MAE | MinT MAE | Largest independent imbalance¹ |
|---|---:|---:|---:|---:|---:|
| 30 min gap | 16,032 | 104.04 | 100.54 | 100.51 | 284.23 |
| 150 min gap | 16,032 | 110.59 | 106.02 | 105.74 | 416.70 |

All values in MW except counts. ¹Maximum absolute difference over every
time and all three equations (not necessarily at the top node).
[All nodes and bounds](../reports/v5_hierarchy.csv) ·
[Consistency checks](../reports/v5_hierarchy_checks.csv) ·
[Predictions](../reports/v5_hierarchy_predictions.csv.gz)

## What the totals mean

[Electricity Authority EMI Demand Trends](https://www.emi.ea.govt.nz/Wholesale/Reports/W_GD_C)
reports five regional half-hour GWh quantities. Multiply by 2,000 for
average MW. NI = UNI + CNI + LNI; SI = USI + LSI; TOTAL = NI + SI.
If any child is missing the corresponding parent is unknown, not a partial sum.

**These sums are not official national, island or GXP forecasts.** An
independent download of the same report's NZ-level **observations** found
7,264 of 16,032 half-hours where the five-zone sum differed, by at most
4 MW (mean absolute gap 0.94 MW). This is consistent with three-decimal GWh
reporting; no cause is assumed. No NZ-level observation is a forecast input.
Also, 137 UNI half-hours differ from the earlier 2026 snapshots, by at
most 2 MW. Do not compare MAEs directly across source vintages.
[Observed-series audit](../reports/v5_hierarchy_audit.json) ·
[Five-zone source](../data/snapshots/v5_hierarchy_2026.csv.manifest.json) ·
[National check](../data/snapshots/v5_hierarchy_observed.csv.manifest.json)

## Information boundary and method

- All 16,032 NZ half-hour **targets** from 1 January through 30 November 2026
  are present, including both daylight-saving changes. The first nominal
  issue is 18:00 NZDT on 31 December 2025. For a target starting at issue
  plus 6 h, the newest eligible observation ends at issue minus 30 or
  150 min. Gaps are simulated, not measured publication delays. The 256,512
  exported rows represent repeated, nested views of the same times.
- Fit independent squared-error histogram gradient boosters to ramp residuals
  on 2023–24, one per node and gap, with the same own-history and calendar
  features as the V4 design. Estimate error covariance using **out-of-fit**
  2025 predictions only. Require a seven-day buffer after the last fit
  target ends before calibration, and likewise before the first test issue.
  Exclude incomplete training/calibration labels or missing anchors on
  a common grid; fail on any incomplete evaluation window. Revisions and
  historical lookbacks mean this is retrospective, not a prospective trial.
- Bottom-up sums the five leaf forecasts. MinT projects the eight direct
  forecasts through the summing matrix S. Estimate W by applying Ledoit–Wolf
  shrinkage to standardized calibration errors and restoring scales.
  Solve for G = (SᵀW⁻¹S)⁻¹SᵀW⁻¹ and return SG times each base forecast.
  G and all cutoffs are in the [run record](../reports/v5_hierarchy.json).
  This is a minimum-variance motivation under assumptions, not a guarantee
  of a lower absolute error. [MinT method](https://doi.org/10.1080/01621459.2018.1448825).
- Compare absolute errors at identical targets. Use 2,000 paired circular
  seven-day calendar block resamples. These descriptive intervals do not
  adjust for multiple comparisons, revisions or differences between years.

## Reproduce

With the base requirements, all checks below are offline:

```sh
python -m src.v5.hierarchy
python -m src.v5.hierarchy_audit
python -m pytest -q tests/test_v5_hierarchy.py
```

Optional new EMI downloads to **fresh files** (not automatically used):

```sh
python -m src.v5.hierarchy --freeze-new-panel data/interim/zones-new.csv.gz
python -m src.v5.hierarchy_audit --freeze-observed data/interim/nz-new.csv.gz
```

Design and evidence checks used Kassis, T., Agarwal, V., He, Y., Patel, D.,
& Brueckner, A. M. (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
