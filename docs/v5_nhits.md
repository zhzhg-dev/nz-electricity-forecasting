# Portable N-HiTS | UNI demand

This is the point-only **shadow challenger** from the [V4 delayed-feed
experiment](v4_deep.md). The three-member model can score an incoming window
on CPU without a training environment, network calls or Python pickles. It
does not generate the intervening half-hours or a calibrated interval.
Numerical parity is a deployment check, not new evidence of accuracy. With a
prompt feed, the V3 blend had lower pooled MAE in the V4 comparison.

## Request contract

```python
from src.v5.nhits import predict_points

# loads: pandas.Series in MW, indexed by UTC half-hour start
points = predict_points(loads)  # {0.5: MW, 1.0: MW, 6.0: MW, 24.0: MW}
```

Supply exactly 1,345 consecutive half-hours ending one slot **before** the
issue time. Leave unavailable readings as NaN, including the trailing slots:
dropping those timestamps would silently move the inferred issue. Targets
start at issue plus the specified number of hours. A timezone-aware index
is required; calculations use UTC elapsed slots and NZ calendar features.
The caller is responsible for transmitting only values known at issue.

- Accept zero through seven trailing NaNs and at most six internal gaps.
  Delays 0, 1, 5 and 7 were studied. Intermediate delays 2, 3, 4 and 6 are
  interpolation in an input feature, **not separately validated**. Likewise,
  accepting internal gaps does not establish their forecast quality.
- No backward filling. Forward-fill measured lag features within the request;
  the seasonal median instead skips missing weekly analogues. Require at
  least one raw analogue per horizon. Invalid grids, infinite or negative
  values, stale tails and non-finite features raise `ValueError`.
- Use the latest reading plus the mean of three historical weekly ramps as
  the anchor. The network sees a 336-slot trace scaled by (MW − 1500) / 400
  and 23 known features per lead. Two blocks pool by 12 and 2 respectively,
  subtracting the coarse backcast before the second block. Add their linearly
  interpolated residuals × 100 MW to the anchor and average the three seeds.

## Release and verification

The [compressed artifact](../models/v5_nhits.npz) contains 36 numerical
float32 weight and bias arrays. The [manifest](../models/v5_nhits.json)
records the fixed scaling, model format, SHA-256 hashes and comparison.
The runtime verifies the release once per process, loads with
`allow_pickle=False`, checks names, shapes and finite values, and caches
read-only arrays. Deploy the trusted pair together and restart the process.
The checksum detects mismatches; it is not a signature.

| Check against released Jan–Nov 2026 V4 points | Result |
|---|---:|
| Matched issue × lead × delay rows | 256,008 |
| Mean absolute numerical difference | 0.00000586 MW |
| Maximum absolute numerical difference | 0.00009196 MW |
| Release ceiling | 0.005 MW |

The audit uses the V4 batched features for all rows and compares a bounded
request in each inference batch. Tests separately compare the public API
with released values at four dates, including both NZ clock changes. Small
floating-point differences are expected across numerical kernels. The
reference outcomes are not used to fit or correct the weights.

Run these offline checks with the ordinary application dependencies and pytest:

```sh
python -m pytest -q tests/test_v5_nhits.py
python -m src.v5.nhits --certify
```

Certification rewrites the manifest only after passing parity. For a full
rebuild use a separate checkout with `requirements-v4-deep.txt` installed.
Run `python -m src.v5.nhits_train` before the two checks above. This writes
new candidate weights. Use the locked V4 hyperparameters, pre-2026 snapshot,
33,487 fit origins (2023–24), 8,599 validation origins (first half of 2025)
and seeds 42, 314, 2718. The selected epochs must match 7, 8, 8 respectively.
A failed rebuild or parity gate must not replace a working release.
