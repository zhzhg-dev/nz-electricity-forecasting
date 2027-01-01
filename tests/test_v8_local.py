"""Synthetic checks against NZ autumn and spring clocks and the elapsed V7 anchor."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.models.registry import HISTORY
from src.v5.profile import lag_features
from src.v8.local import features


@pytest.fixture
def load():
    index = pd.date_range(boundary("2026-03-01"), boundary("2026-11-01"), freq=SLOT)
    return pd.Series(np.arange(len(index), dtype=float), index=index)


def _at(load, label):
    target = pd.Timestamp(label, tz=ZONE).tz_convert("UTC")
    k = load.index.get_loc(target)
    issues = pd.DatetimeIndex([target - 12*SLOT])
    return k, issues


@pytest.mark.parametrize("day, count", [("2026-04-05", 50), ("2026-05-05", 48),
                                        ("2026-09-27", 46)])
def test_separate_rows_even_when_clock_repeats(load, day, count):
    start = boundary(day)
    stop = (start.tz_convert(ZONE) + pd.DateOffset(days=1)).tz_convert("UTC")
    issues = pd.date_range(start, stop, freq=SLOT, inclusive="left") - 12*SLOT
    result = features(load, issues)
    assert result.index.equals(issues) and len(result) == count
    assert np.isfinite(result.to_numpy()).all()
    if count == 50:  # two targets at local 02:00, first in summer time
        assert result.k1_shift_slots.iloc[[4, 6]].tolist() == [0, -2]


@pytest.mark.parametrize("target, shift", [("2026-04-05 06:00", -2), ("2026-09-27 06:00", 2)])
def test_ramp_uses_each_endpoints_own_clock(load, target, shift):
    k, issues = _at(load, target)
    row = features(load, issues).iloc[0]
    assert row.k1_shift_slots == shift and row.j1_shift_slots == 0
    assert row.local_median == k - 2.5*336 + shift
    assert row.local_ramp == k + shift
    _, anchor = lag_features(load, [k-12], 12, 24, max_tail=36)
    assert row.ramp_delta == row.local_ramp - anchor[0]
    assert row.median_delta == row.local_median - anchor[0]


def test_repeated_lag_chooses_equal_offset_and_spring_gap_falls_back(load):
    k, issues = _at(load, "2026-04-12 02:30")
    # Prior week 02:30 occurs twice; choose UTC+12 rather than the first (UTC+13).
    load.iloc[k-336-2] += 300
    row = features(load, issues).iloc[0]
    assert row.k1_available == 1 and row.k1_shift_slots == 0
    # The j endpoint falls before the transition in week one, unlike k.
    assert row.j1_shift_slots == -2 and row.fallback_n == 0
    assert row.local_ramp == pytest.approx(k + 2/3)
    _, issues = _at(load, "2026-10-04 02:30")
    row = features(load, issues).iloc[0]
    assert row.k1_available == 0 and row.k1_shift_slots == 0 and row.fallback_n == 1


def test_missing_civil_and_missing_elapsed_aggregate_without_row_loss(load):
    k, issues = _at(load, "2026-04-06 08:00")
    load.iloc[k-336-2] = np.nan
    load.iloc[k-336] = k+9
    row = features(load, issues).iloc[0]
    assert row.fallback_n == 1 and row.k1_available == 0
    assert row.local_ramp == pytest.approx(k + (336+9+2)/3)
    load.iloc[k-336] = np.nan
    assert features(load, issues).iloc[0].local_ramp == k


def test_no_pairs_falls_back_to_original_anchor(load):
    k, issues = _at(load, "2026-04-05 06:00")
    j = k-12-25
    load.iloc[j-336*np.arange(1, 4)] = np.nan
    row = features(load, issues).iloc[0]
    assert row.fallback_n == 3
    assert row.local_ramp == k-2.5*336
    assert row.ramp_delta == 0


@pytest.mark.parametrize("delay", [5, 24, 36])
def test_invariant_to_hidden_values_and_shortest_legal_history(load, delay):
    k, issues = _at(load, "2026-04-06 06:00")
    i = k - 12
    result = features(load, issues, delay)
    load.iloc[i-delay:] = 98765.
    pd.testing.assert_frame_equal(features(load, issues, delay), result)
    pd.testing.assert_frame_equal(features(load.iloc[i-HISTORY:i], issues, delay), result)
    with pytest.raises(ValueError):
        features(load.iloc[i-HISTORY+1:i], issues, delay)


def test_bad_inputs_rejected(load):
    k, issues = _at(load, "2026-06-06 06:00")
    with pytest.raises(ValueError):
        features(load.drop(load.index[k-100]), issues)
    with pytest.raises(ValueError):
        features(load, issues.append(issues))
    with pytest.raises(ValueError):
        features(load, issues + pd.Timedelta(minutes=1))
    load.iloc[k-336*np.arange(1, 5)] = np.nan
    with pytest.raises(ValueError, match="anchor"):
        features(load, issues)
