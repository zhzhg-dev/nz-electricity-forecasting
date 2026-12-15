# Storage economics | What does a price forecast change?

## Locked replay design

The question is whether an **archived price forecast** improves the simulated
operating margin of a small, hypothetical grid battery relative to a schedule
based on mature historical prices alone. This is a retrospective experiment
on a previously inspected market year, not a bid, realised earnings, a
valuation, a customer bill, or an operational control tool. The UNI regional
load forecasts are not forecasts of this hypothetical asset's meter.

- **Population:** each NZ trading day from 1 December 2025 to 30 November
  2026 at OTA2201, HAY2201 and BEN2201. These are three alternatives for
  siting one hypothetical battery. Do not sum them into portfolio earnings.
- **Primary comparison:** one-hour PRSS vs the identical optimiser using only
  a historical profile at OTA2201. Other sites, comparisons, downside and
  sensitivity results are diagnostics. Include all days and all trading
  periods, including 46- and 50-period days and forecast outages.
- **Information set:** use the [nodal replay](nodal_study.md) at target start
  minus 60 minutes. Its latest eligible official [PRSS](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/forecast-prices/prss/)
  run plus **assumed** ten-minute release lag cannot postdate issue. The compact
  input stores one eligible price per target, not the full schedule visible at
  that issue. It would be leakage to optimise against the vector of all the
  day's one-hour forecasts at midnight.
- **Historical inputs:** before the first decision for each NZ target day,
  freeze the last 1,344 contiguous half-hours (28 elapsed days) whose
  [settlements](https://www.ea.govt.nz/data-and-insights/datasets/wholesale/dispatch-and-pricing/final-energy-prices/)
  ended at least seven elapsed days earlier. Estimate median price by NZ
  wall-clock half-hour; repeated hours share a bucket. This D+7 assumption
  is a conservative modelling convention, not measured receipt time. The
  stress allowance is the 75th percentile of absolute one-hour PRSS errors
  on those mature targets with forecasts. No fitting on the test day's
  settlements; settlement revisions are not reconstructed.
- **Assumptions:** 1 MW AC power, 2 MWh usable internal energy, 95% charge
  efficiency and 95% discharge efficiency (90.25% round trip); zero energy at
  both ends of each NZ day. Energy changes in 0.025 MWh increments. The allowed
  extremes per half-hour are +0.475 and −0.525 MWh internally, or 0.5 MWh
  imported and 0.49875 MWh exported. No simultaneous import and export.
  Deduct a hypothetical NZ$10/MWh **exported** wear allowance. No fixed
  costs, capex, financing, fees, additional network losses, taxes, other
  revenues, outages of the battery, bid acceptance, or price impact.
- **Endpoint:** sum of realised-price simulated energy margins net of the
  wear allowance, NZD. Show losing days and worst day, not only the total.
  Use 2,000 paired circular seven-NZ-day block resamples, sharing dates
  between strategies and nodes. These 95% percentile ranges describe
  variability within the observed year, conditional on recorded decisions;
  no policy is retrained on shuffled data. Sites share market shocks.

## Results

Net operating margin after assumed wear, NZD over 365 NZ days. The oracle
uses future prices and is **not** an implementable strategy. Positive values
are not evidence of investment profitability.

| Node | Idle | Fixed clock | Mature profile | One-hour PRSS | Buffered PRSS | Oracle ceiling |
|---|---:|---:|---:|---:|---:|---:|
| Ōtāhuhu · OTA2201 | 0 | 20,492 | 28,653 | 23,307 | 16,445 | 92,716 |
| Haywards · HAY2201 | 0 | 13,575 | 20,231 | 17,232 | 12,765 | 79,310 |
| Benmore · BEN2201 | 0 | −186 | 5,938 | 6,973 | 6,658 | 54,904 |

At Ōtāhuhu the point estimate for PRSS minus the mature profile was
**−NZ$5,345** (paired 95% block range −13,690 to +1,837). Relative to the
simpler clock rule, PRSS instead gained NZ$2,815 (−1,978 to +7,721).
Neither range excludes zero. The sign depends on the baseline. The study
does not establish that this use of forecast prices adds value. It also
does not test the full multi-period PRSS schedule.

The buffer reduced loss days at this node from **95 to 77** and improved
the worst individual day from −NZ$212 to −NZ$168. It cut exported energy
from 725 to 457 MWh and the net margin by NZ$6,862. Loss days alone favour
inactivity: the idle control has none. Inspect participation and earnings
together. Every site has 17,520 half-hours, including 21 without a valid
PRSS signal. For those slots the forecast policies use the frozen profile,
retaining the buffer for the stressed policy.

**Wear sensitivity, holding the recorded actions fixed:** at Ōtāhuhu a
hypothetical NZ$25 per exported MWh instead of NZ$10 changes the profile
margin to NZ$10,396 and PRSS to NZ$12,433. The order reverses because the
profile cycles more. Reprice each ledger using `gross_nzd − rate × discharge_mwh`.
This is not a re-optimised comparison, and the oracle at the original cost
must not be reused as an upper bound at the new rate. For a new optimisation
use `simulate(load_panel(), wear=25.)` and recompute the summaries.

## Decision rule

Each period's action is the signed change in internal energy. For change
ΔE, AC imports are max(ΔE,0)/0.95 and AC exports are max(−ΔE,0) × 0.95.
Positive settlement price earns revenue on export and incurs cost on
import. The recorded operating margin uses observed prices, never the
planning stress penalty:

```text
gross = final_price × (export − import)
net   = gross − 10 × export
```

| Policy | Information available at issue | Action |
|---|---|---|
| idle | None | Stay empty. |
| fixed | NZ clock | Charge from 00:00 through 01:30 and at 03:00 until full; discharge at 17:00, 17:30, 18:00, 18:30 until empty. These clock slots avoid NZ's 02:00 DST transition. |
| profile | Frozen historical profile | Optimise the day using only local-clock medians. |
| prss | Profile plus the target's eligible one-hour forecast | Replace the current slot price only, commit that action and reconsider the next one at its issue. |
| risk | As above plus historical absolute-error buffer | Apply an adverse spread to both the current slot and the future profile, using the same buffer all day. |
| oracle | All final prices in the target day | Maximise net with full hindsight and identical physical constraints. |

The solver enumerates feasible transitions over 81 energy states by
backward dynamic programming. With price p, wear w, buffer b and AC
import/export quantities c and d, the planning reward is
`p × (d − c) − w × d − b × (d + c)`. The buffer represents the adverse
edge of a price interval; its historical magnitude is a stress assumption,
**not** guaranteed coverage or a calibrated forecast of future profile
errors. The unstressed policies use zero buffer.

For each state and time, maximise planning reward plus the next state's
value. Only the empty state has finite terminal value. For receding-horizon
policies the continuation uses frozen prices, never future PRSS runs. The
forward pass uses each newly eligible signal to select **one** transition.
SoC at that future commitment is implied by earlier actions, assuming
perfect execution. The oracle is a bound only under the same grid, daily
terminal requirement, wear rate and other assumptions. It is not an
estimate of accessible earnings.

## Reproduction and audit

From the repository root with the standard Python environment:

```sh
python -m src.v5.storage
python -m pytest -q tests/test_v5_storage.py
```

The run checks the compact nodal input hash against its
[source manifest](../data/snapshots/nodal_sources.json) and operates
offline. Tests perturb future prices and forecast vintages, check small
Bellman problems against exhaustive search, enforce power and energy
constraints, re-solve clock changes, and reconcile the settlement ledger
to the summary. The oracle is excluded from policy ranks. In the summary
`lo` and `hi` refer to the fixed-clock contrast; the profile and PRSS
contrasts have their own named bounds. The half-hour export records
`soc_mwh` **after** the transition. The buffer and PRSS columns describe the
input environment, not information consumed by every policy.

[Annual comparison](../reports/v5_storage.csv) ·
[Daily results](../reports/v5_storage_daily.csv) ·
[Half-hour audit trail](../reports/v5_storage_dispatch.csv.gz) ·
[Assumptions and hashes](../reports/v5_storage.json) ·
[Simulation code](../src/v5/storage.py)

Design and evidence-review procedures: Kassis, T., Agarwal, V., He, Y.,
Patel, D., & Brueckner, A. M. (2026).
[Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065).
