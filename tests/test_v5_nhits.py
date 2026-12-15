"""Bounded UNI messages against the released V4 point forecasts, without torch."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import boundary
from src.models.forward import history
from src.models.v4_deep_data import inputs
from src.v5 import nhits as n


@pytest.fixture(scope="module")
def released():
    series = history(n.PATHS.root/"data/snapshots")
    rows = pd.read_csv(n.PATHS.reports/"v4_deep_predictions.csv.gz", parse_dates=["issue_utc"],
                       usecols=["issue_utc", "missing_slots", "horizon_hours", "nhits_mw"])
    return series, rows.set_index(["issue_utc", "missing_slots", "horizon_hours"]).sort_index()


@pytest.mark.parametrize("date", ["2026-01-03", "2026-04-05", "2026-09-27", "2026-11-15"])
@pytest.mark.parametrize("delay", n.DELAYS)
def test_released_points(released, date, delay):
    series, rows = released
    issue = boundary(date)
    loads = series.loc[issue-n.HISTORY*n.SLOT:issue-n.SLOT].copy()
    if delay:
        loads.iloc[-delay:] = np.nan
    expected = rows.loc[(issue, delay), "nhits_mw"].to_dict()
    assert set(expected) == {.5, 1., 6., 24.}
    assert n.predict_points(loads) == pytest.approx(expected, abs=n.MAX_ERROR_MW, rel=0)


@pytest.fixture
def message():
    idx = pd.date_range("2026-03-10", periods=n.HISTORY, freq=n.SLOT, tz="UTC")
    return pd.Series(1500. + 100*np.sin(np.arange(n.HISTORY)/9), index=idx)


@pytest.mark.parametrize("delay", range(8))
def test_bounded_gaps(message, delay):
    message.iloc[[1, 53, 80, 131, 1202, 1336]] = np.nan
    if delay:
        message.iloc[-delay:] = np.nan
    snapshot = message.copy()
    bounded = n.request(message)
    np.testing.assert_allclose(bounded.known[0, :, 9], delay/7)
    if delay in n.DELAYS:
        clock = n.calendar(pd.date_range(message.index[0], periods=n.HISTORY+49, freq=n.SLOT))
        full = inputs(message.to_numpy(), clock, np.array([n.HISTORY]), delay)
        for field in ("past", "known", "anchor", "seasonal"):
            np.testing.assert_array_equal(getattr(full, field), getattr(bounded, field))
    assert np.isfinite(list(n.predict_points(message).values())).all()
    pd.testing.assert_series_equal(message, snapshot)


def test_bad_payloads(message):
    for invalid in (message.iloc[1:], message.tz_localize(None), message.iloc[::-1],
                    message.shift(freq="1min"), message.astype(bool)):
        with pytest.raises(ValueError):
            n.predict_points(invalid)
    for positions, value in [
        ([-1], np.inf), ([-3], -1), (range(7), np.nan), (range(-8, 0), np.nan),
        (n.HISTORY + 1 - n.LOOKBACK*np.arange(1, 5), np.nan),
    ]:
        bad = message.copy()
        bad.iloc[positions] = value
        with pytest.raises(ValueError):
            n.predict_points(bad)


def test_numerical_weights_only():
    weights = n.load_weights()
    assert len(weights) == 36
    assert all(w.dtype == np.float32 and not w.flags.writeable for w in weights.values())
    with pytest.raises(ValueError, match="mismatch"):
        n.load_weights(n.MANIFEST, n.MANIFEST)
