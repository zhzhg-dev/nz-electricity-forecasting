"""Fast synthetic checks of the historical experiment; no model training or pilot I/O."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.v7 import years


@pytest.fixture
def demand():
    times = pd.date_range(boundary("2023-01-01"), boundary("2026-12-01"),
                          freq=SLOT, inclusive="left")
    return pd.Series(1200., index=times)


def test_changing_embargo_and_future_cannot_change_fit(demand):
    x, y, original = years._training(demand, 2024)
    demand.loc[boundary("2023-12-24"):] = 3000.
    x2, y2, changed = years._training(demand, 2024)
    assert original == changed
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, y2)
    assert pd.Timestamp(original["last_train_target_end_utc"]) == boundary("2023-12-24")
    assert pd.Timestamp(original["fit_cutoff_utc"]) == boundary("2024-01-01")-years.MARGIN
    assert np.all(x[:, 1] == 24)


def test_late_target_end_not_just_target_start_is_rejected(demand, monkeypatch):
    # Last target ends at midnight, five minutes too late for the D+7 fit cutoff.
    issue = boundary("2024-01-01")-years.BUFFER-13*SLOT
    monkeypatch.setattr(years.long_gap_train, "samples",
                        lambda *_: (pd.DatetimeIndex([issue]), None, None, None))
    with pytest.raises(ValueError, match="embargo"):
        years._training(demand, 2024)


def test_expanding_folds_target_bands_and_signed_controls(demand, monkeypatch):
    fits = []

    class Constant:
        def __init__(self, **params):
            assert not params["allow_writing_files"] and params["loss_function"] == "MAE"

        def fit(self, x, residual):
            fits.append((self, len(x)))
            assert not residual.any()
            return self

        def predict(self, x, **kwargs):
            return np.full(len(x), 10.)

    monkeypatch.setattr(years, "CatBoostRegressor", Constant)
    outputs = {}

    def collect(year, points):
        assert year not in outputs and points.index.is_unique
        assert points.index[0] == boundary(f"{year}-01-01")
        assert points.index[-1]+13*SLOT == boundary(f"{year}-12-01")
        assert (points == 1210.).all()
        outputs[year] = len(points)
        points.iloc[:] = 0.  # Callback consumers cannot change the scores.

    results = years.run(demand, predictions=collect)
    assert len(fits) == len(set(tree for tree, _ in fits)) == 3
    whole = results[results.period == "all"]
    assert whole.year.tolist() == [2024, 2025, 2026]
    assert whole.train_n.tolist() == [n for _, n in fits]
    assert (whole.train_n.diff().dropna() > 0).all()
    assert whole.n.tolist() == [16068, 16020, 16020]
    assert outputs == dict(zip(whole.year, whole.n, strict=True))
    assert (results.n == results.scheduled).all()
    # First issue is midnight, so +6 h still includes the entire first morning.
    assert results[results.period == "morning"].n.tolist() == [4020, 4008, 4008]
    assert results[results.period == "winter"].n.tolist() == [4416]*3
    assert results.high_mae_mw.isna().all() and results.high_bias_mw.isna().all()
    assert (results.high_n == 0).all()
    for control in ("seasonal", "ramp", "anchor"):
        assert (results[f"{control}_mae_mw"] == 0).all()
        for suffix in ("mw", "lo_mw", "hi_mw"):
            assert (results[f"delta_{control}_{suffix}"] == 10).all()


@pytest.mark.parametrize("bad", ["duplicate", "hole", "naive", "negative", "infinite"])
def test_invalid_grid_or_load_rejected_before_fit(demand, bad):
    if bad == "duplicate":
        demand = pd.concat([demand.iloc[:1], demand.iloc[:-1]])
    elif bad == "hole":
        demand = demand.drop(demand.index[42])
    elif bad == "naive":
        demand = demand.tz_localize(None)
    else:
        demand.iloc[42] = -1. if bad == "negative" else np.inf
    with pytest.raises(ValueError, match="grid|Invalid demand"):
        years.run(demand)
