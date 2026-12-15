# Monthly adaptation on frozen forecasts

A monthly reweighting **does not clearly improve on N-HiTS** in this replay.
At 6 h with five missing slots, the stack averaged 41.88 MW absolute error on
10,246 eligible issues in May–November 2026. It beat N-HiTS in five of seven
months, but the paired difference of −0.44 MW has a descriptive 95% interval
that includes zero. These numbers are for a shorter period than the full V4
comparison. No model is promoted.

| Frozen comparator | MAE (MW) | Stack minus comparator (MW) | Paired 95% bounds |
|---|---:|---:|---:|
| N-HiTS | 42.33 | −0.44 | −0.91 to +0.04 |
| PatchTST | 43.49 | −1.60 | −2.35 to −0.85 |
| CatBoost median | 46.81 | −4.93 | −6.37 to −3.48 |
| V3 policy | 78.57 | −36.68 | −45.53 to −28.39 |

## Protocol

1. Join the saved predictions one-to-one on issue time, lead and missing slots.
   Keep the original release boundaries, including omissions when targets would
   cross October or November's release end. Group by issue month in NZ time.
2. At local midnight on the first of each month, let `c = origin − 7 days`.
   Only labels with half-hour **target ends** in `(c − 90 days, c]` enter the fit.
   Require all 4,320 elapsed half-hours. May is the first monthly origin with a
   complete window and embargo. Each later origin can use newly matured labels
   from prior scored months. No saved model is retrained.
3. For each of the 16 lead/delay combinations, fit nonnegative weights summing
   to one with no intercept. Minimize mean `sqrt(1 + error_mw²)` via SLSQP from
   equal weights. Freeze weights until the next local monthly boundary and
   score actual absolute errors in MW. At the focal lead/delay, the N-HiTS
   weight ranged from 0.438 to 0.812 across monthly refits.
4. Pool all eligible rows, not monthly means. Intervals resample paired loss
   differences with 2,000 circular seven-day NZ target-day blocks. They do not
   include refitting uncertainty or adjust for multiple comparisons.

This diagnostic was designed **after** examining the 2026 results. The seven-day
buffer is a simulated availability rule for labels, not evidence that every
published value had arrived or stopped changing by then. Final snapshots can
contain revisions unavailable at historical issue time. The comparison cannot
separate gains from blending versus periodic refitting; that would require a
pre-locked static stack with the same inputs and an unseen evaluation period.

Run `python -m src.v4.monthly` and `python -m pytest -q tests/test_v4_monthly.py`
from the repository root. See [folds, clocks and weights](../reports/v4_monthly_folds.csv)
and [all comparisons](../reports/v4_monthly.csv). Columns ending in `_delta`
use stack minus comparator MAE; negative favors the stack.
