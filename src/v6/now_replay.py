"""Historical stress test only. The open half-hour's final UNI value is an oracle.

No sensor readings, issuance or trial scoring. All scenarios share issue times;
the same synthetic error draw is scaled across noise levels and reused across gaps.
"""
import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import boundary
from src.models.forward import block_bounds, history
from src.models.registry import HISTORY
from src.v6 import long_gap, nowcast

GAPS = (8, 12, 18, 24, 30, 36)
SEED = 241227
REPORT = PATHS.reports/"nowcast_sensitivity.csv"


def origins(s):
    """i−1 is the open interval, i+12 the six-hour target. Require both on every gap."""
    start, end = s.index.searchsorted([boundary("2026-01-01"), boundary("2026-12-01")])
    i = np.arange(max(HISTORY+1, start), end-long_gap.LEAD)
    good = np.isfinite(s.to_numpy())
    holes = np.r_[0, (~good).cumsum()]
    keep = np.ones(len(i), dtype=bool)
    for t in (i-1, i+long_gap.LEAD):
        keep &= good[t] & good[t[:, None]-336*np.arange(1, 5)].any(axis=1)
    for d in GAPS:
        keep &= good[i-d-1] & (holes[i-d]-holes[i-HISTORY] <= 6)
    if not keep.any():
        raise ValueError("No common historical origins")
    return i[keep]


def replay(s):
    i = origins(s)
    current, future = s.to_numpy()[i-1], s.to_numpy()[i+long_gap.LEAD]
    z = np.random.default_rng(SEED).standard_normal(len(i))
    simulated = dict(oracle=current, noise50=current+50*z, noise100=current+100*z,
                     bias100=current+100)
    now_version, model = nowcast.load()
    gap_version, gap = long_gap.load()
    rows = []
    for delay in GAPS:
        d = np.full_like(i, delay)
        x, anchor = nowcast.design(s, i, d)
        prior = nowcast.predict(model, x, anchor)
        prior_error = np.abs(prior-current)
        seasonal_error = np.abs(x[:, 4]-current)
        prior_delta = prior_error-seasonal_error
        prior_low, prior_high = block_bounds(s.index[i], prior_delta)

        p50 = long_gap.predict(gap, *long_gap.design(s, i, d))[:, 1]
        errors = {}
        for name, proxy in simulated.items():
            adjusted = nowcast.adjust(model, d, prior, proxy, p50)
            errors[name] = np.abs(adjusted-future)
        p50_error = np.abs(p50-future)
        delta = errors["noise50"]-p50_error
        low, high = block_bounds(s.index[i], delta)
        rows.append(dict(tail_slots=delay, gap_hours=delay//2, n=len(i),
                         prior_mae_mw=prior_error.mean(), seasonal_mae_mw=seasonal_error.mean(),
                         prior_delta_mw=prior_delta.mean(), prior_low_mw=prior_low,
                         prior_high_mw=prior_high, p50_mae_mw=p50_error.mean(),
                         **{k+"_mae_mw": v.mean() for k, v in errors.items()},
                         noise50_delta_mw=delta.mean(), noise50_low_mw=low, noise50_high_mw=high,
                         seed=SEED, now_version=now_version, gap_version=gap_version))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = replay(history(PATHS.root/"data/snapshots"))
    table.to_csv(REPORT, index=False, float_format="%.6f", lineterminator="\n")
    print("Synthetic final-UNI oracle stress only; not live grid performance.")
    print(table.drop(columns=["now_version", "gap_version"]).round(3).to_string(index=False))
