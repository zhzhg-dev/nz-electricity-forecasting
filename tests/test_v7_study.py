import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.models.forward import block_bounds
from src.v5 import weather
from src.v7 import intervals, long, metrics, study


def sample():
    idx = pd.date_range(boundary("2026-01-01"), boundary("2026-04-02"),
                        freq=SLOT, inclusive="left")
    high = np.arange(len(idx)) % 4 == 0
    point = np.where(high, 1700., 1400.)
    frame = pd.DataFrame({"p05": point-20, "p50": point, "p95": point+20}, index=idx)
    actual = frame.p95+np.where(high, 60., 10.)
    return frame, actual


def test_level_calibration_never_uses_recent_or_current_outcomes():
    frame, y = sample()
    today = frame.index >= intervals.VALID
    corrections = intervals.adjustments(frame, y, 28, grouped=True)
    expected = np.where(frame.p50[today] >= intervals.GROUP_AT, 60., 10.)
    np.testing.assert_array_equal(corrections.extra_mw[today], expected)
    y.loc[frame.index+13*SLOT+weather.BUFFER > intervals.VALID-weather.MARGIN] = 3800.
    changed = intervals.adjustments(frame, y, 28, grouped=True)
    pd.testing.assert_frame_equal(changed, corrections)


def test_small_group_reverts_to_pool_and_guard_never_narrows():
    frame, y = sample()
    frame.loc[frame.index < intervals.VALID] -= 150.
    variants = intervals.variants(frame, y)
    today = frame.index >= intervals.VALID
    thin = today & (frame.p50 >= intervals.GROUP_AT)
    assert thin.any() and variants["level28"].fallback[thin].all()
    assert not variants["level28"].fallback[~thin].any()
    np.testing.assert_array_equal(variants["level28"].extra_mw[thin],
                                  variants["pool28"].extra_mw[thin])
    for key in ("pool90", "level28"):
        assert (variants["guard"].extra_mw >= variants[key].extra_mw).all()


def test_reject_bad_labels_and_crossed_band():
    frame, y = sample()
    with pytest.raises(ValueError):
        intervals.adjustments(frame, y.iloc[::-1], 28)
    with pytest.raises(ValueError):
        intervals.adjustments(frame.assign(p05=2000.), y, 28)
    assert intervals.radius(np.arange(19)) == 17
    assert intervals.radius(-np.ones(20)) == 0


def test_monthly_fit_ignores_non_mature_labels(monkeypatch):
    frame, y = sample()
    monkeypatch.setattr(long, "CALENDAR", long.CALENDAR[1:3])
    monkeypatch.setattr(long, "FIRST", long.CALENDAR[0])
    monkeypatch.setattr(long, "STOP", long.CALENDAR[1])
    x = pd.DataFrame({"base": frame.p50.to_numpy(), "time": np.arange(len(y))})
    fit, folds = long.monthly(frame.index, x, y.to_numpy())
    cutoff = long.CALENDAR[0]-weather.MARGIN
    assert folds.iloc[0].last_target_end_utc+weather.BUFFER <= cutoff
    y.loc[frame.index+13*SLOT+weather.BUFFER > cutoff] = 4200.
    changed, _ = long.monthly(frame.index, x, y.to_numpy())
    pd.testing.assert_frame_equal(fit, changed)


def test_paired_matches_seven_day_reference_through_dst():
    times = pd.date_range(boundary("2026-03-01"), boundary("2026-05-01"), freq=SLOT)
    delta = np.sin(np.arange(len(times))*.07)
    result = metrics.paired(times, delta)
    np.testing.assert_allclose([result["lo_7d"], result["hi_7d"]], block_bounds(times, delta))


def test_warning_start_requires_actual_previous_slot():
    idx = pd.date_range(boundary("2026-07-01"), periods=4, freq=SLOT)
    target = idx+12*SLOT
    y = pd.Series([1900., 1900., 1500., 1900., 1900.], index=target.insert(0, target[0]-SLOT))
    frame = pd.DataFrame({"actual_mw": y.iloc[1:].to_numpy()}, index=idx)
    arms = {name: pd.DataFrame({"risk": [.9, .4, .2, .1]}, index=idx)
            for name in weather.LAGS}
    scored = metrics.warnings(frame, arms, y, 24).iloc[0]
    assert (scored.starts, scored.caught, scored.false, scored.missed) == (1, 1, 1, 1)
    assert scored.loss_4to1 == 5


def test_export_verification_rejects_drift_and_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "_inputs", lambda: {"example": "test"})
    tables = {"mock": pd.DataFrame({"score": [1/3]})}
    folder = tmp_path / "v7"
    study.export(tables, folder)
    study.verify(tables, folder)
    with pytest.raises(FileExistsError):
        study.export(tables, folder)
    with pytest.raises(AssertionError):
        study.verify({"mock": pd.DataFrame({"score": [2.]})}, folder)
    (folder/"mock.csv").write_text("score\n1\n")
    with pytest.raises(ValueError, match="changed reference"):
        study.verify(tables, folder)
