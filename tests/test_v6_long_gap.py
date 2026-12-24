"""Audit the released research estimate with portable inference only (no CatBoost)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import block_bounds, history
from src.models.registry import HISTORY, SOURCE, digest
from src.v5 import profile
from src.v6 import long_gap as gap


@pytest.fixture
def demand():
    t = np.arange(HISTORY+160)
    index = pd.date_range("2026-03-08", periods=len(t), freq=SLOT, tz="UTC")
    return pd.Series(1200.+t/10+150*np.cos(t/8), index=index)


def test_vectorized_origins_share_a_hard_information_cutoff(demand):
    # t - 48 lands on j for d=35, but on the first invisible point for d=36.
    j = HISTORY+5
    d = np.arange(8, 37)
    i = j+1+d
    x, anchor = gap.design(demand, i, d)
    for fill in (np.nan, 999999.):
        changed = demand.copy()
        changed.iloc[j+1:] = fill
        other, base = gap.design(changed, i, d)
        np.testing.assert_array_equal(x, other)
        np.testing.assert_array_equal(anchor, base)
    assert x[-2, -2] == 1
    assert x[-2, -1] == pytest.approx(demand.iloc[j]-anchor[-2])
    np.testing.assert_array_equal(x[-1, -2:], [0, 0])


@pytest.mark.parametrize("d", [8, 12, 13, 24, 25, 35, 36])
def test_live_window_matches_full_design_without_relaxing_v5(demand, d):
    i = HISTORY+50
    cutoff = demand.index[i]-pd.Timedelta(minutes=5)
    loads = profile.request_window(demand.iloc[:i-d], cutoff)
    x, anchor = gap.design(demand, i, d)
    live, live_base = gap.design(loads, HISTORY, d)
    np.testing.assert_array_equal(x, live)
    np.testing.assert_array_equal(anchor, live_base)
    estimate = gap.estimate(loads, cutoff)
    version, model = gap.load()
    assert estimate["version"] == version
    assert estimate["tail_slots"] == d
    assert pd.Timestamp(estimate["last_end_utc"]) == demand.index[i-d]
    q = np.array([estimate[k] for k in ("p05", "p50", "p95")])
    assert np.isfinite(q).all() and 0 <= q[0] <= q[1] <= q[2]
    np.testing.assert_allclose(q, gap.predict(model, x, anchor)[0])
    v5 = profile.forecast(loads, cutoff)
    if d > 12:
        assert v5["status"] == "blocked" and v5["reason"] == "stale_readings"
        assert not v5["forecasts"]
        with pytest.raises(ValueError, match="unsupported_range"):
            profile.matrix(loads, HISTORY, 12, d)
    else:
        assert v5["status"] == "review"


def test_support_gates_and_interval_validation(demand):
    i = HISTORY+50
    cutoff = demand.index[i]-pd.Timedelta(minutes=5)
    for d in (7, 37):
        with pytest.raises(ValueError, match="outside_long_gap_support"):
            gap.design(demand, i, d)
        assert gap.estimate(profile.request_window(demand.iloc[:i-d], cutoff), cutoff) is None
    loads = profile.request_window(demand.iloc[:i-36], cutoff)
    loads.iloc[:6] = np.nan
    assert gap.estimate(loads, cutoff) is not None
    loads.iloc[6] = np.nan
    assert gap.estimate(loads, cutoff) is None
    x, anchor = gap.design(demand, i, 36)
    _, model = gap.load()
    for invalid in ([2., 1., 0.], [0., np.nan, 1.]):
        broken = dict(model, offset=np.tile(invalid, (3, 1)))
        with pytest.raises(ValueError, match="invalid_long_gap_output"):
            gap.predict(broken, x, anchor)


def test_portable_replay_reproduces_released_scores_and_hashes():
    meta = json.loads(gap.ARTIFACT.with_suffix(".json").read_bytes())
    version, model = gap.load()
    assert version == meta["sha256"] == digest(gap.ARTIFACT.read_bytes())
    assert meta["source_sha256"] == digest(SOURCE.read_bytes())
    assert meta["fit_end_exclusive_nz"] < meta["calibration_end_exclusive_nz"] <= "2026-01-01"
    rows = pd.read_csv(PATHS.reports/"long_gap_replay.csv")
    assert rows.tail_slots.tolist() == [8, 12, 18, 24, 30, 36]
    assert set(rows.version) == {version}
    s = history(PATHS.root/"data/snapshots")
    start, end = s.index.searchsorted([boundary("2026-01-01"), boundary("2026-12-01")])
    i = np.arange(start, end-12)
    actual = s.to_numpy()[i+12]
    weekly = np.stack([s.to_numpy()[i+12-w*336] for w in range(1, 5)])
    seasonal_error = np.abs(np.nanmedian(weekly, axis=0)-actual)
    for row in rows.itertuples():
        assert row.n == len(i) == 16020
        x, anchor = gap.design(s, i, row.tail_slots)
        lo, mid, hi = gap.predict(model, x, anchor).T
        error = np.abs(mid-actual)
        delta = error-seasonal_error
        bounds = block_bounds(s.index[i], delta)
        coverage = np.mean((lo <= actual) & (actual <= hi))
        np.testing.assert_allclose(
            [row.mae_mw, row.seasonal_mae_mw, row.paired_delta_mw, row.block_low_mw,
             row.block_high_mw, row.coverage, row.mean_width_mw],
            [error.mean(), seasonal_error.mean(), delta.mean(), *bounds, coverage, (hi-lo).mean()],
            rtol=0, atol=1e-6)
