"""Replay invariants and checked-in forecast audit; no torch, weights or network."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE
from src.models.v4_chronos import (DELAYS, QUANTILES, cohort, forecast, request,
                                   temperature)
from src.models.v4_chronos_score import verify, wis
from src.models.v4_chronos_weights import weights


def test_cohort_has_identical_local_clocks_across_dst():
    times = cohort()
    local = times.tz_convert(ZONE)
    assert len(times.unique()) == 176
    for month in range(1, 12):
        part = local[local.month == month]
        assert set(zip(part.day, part.hour)) == {
            (day, hour) for day in (5, 12, 19, 26) for hour in (3, 9, 15, 21)
        }
    assert (times[0].hour, times[80].hour) == (14, 15)


@pytest.mark.parametrize("delay", DELAYS)
def test_demand_tail_cannot_enter_model(delay):
    issue = cohort()[0]
    index = pd.date_range(issue - 14 * 48 * SLOT, issue + 48 * SLOT, freq=SLOT)
    demand = pd.Series(np.arange(len(index), dtype=float), index=index)
    initial = request(demand, issue, 14, delay, "calendar")
    demand.loc[issue - delay * SLOT:] = 1e6
    changed = request(demand, issue, 14, delay, "calendar")
    np.testing.assert_array_equal(initial["target"], changed["target"])
    assert initial["target"][-1] == 14 * 48 - delay - 1
    assert len(initial["past_covariates"]["clock"]) == 14 * 48 - delay
    clock = initial["future_covariates"]["clock"]
    assert len(clock) == delay + 49
    assert clock[delay] == 3 and clock[delay + 1] == 3.5


def test_temperature_never_reads_newer_runs_or_observed_weather():
    yesterday = pd.Timestamp("2026-03-01", tz="UTC")
    today = yesterday + pd.Timedelta(days=1)
    tomorrow = today + pd.Timedelta(days=1)
    idx = pd.DatetimeIndex([today + pd.Timedelta(hours=7, minutes=30),
                            tomorrow + pd.Timedelta(hours=8)])
    keys = pd.MultiIndex.from_product([[yesterday, today, tomorrow], idx.floor("h")])
    weather = pd.Series([11., 12., 20., 21., 99., 99.], index=keys)
    np.testing.assert_array_equal(temperature(weather, idx, idx[0]), [11., 12.])
    # Just when today's run becomes available, only future entries can change.
    issue = today + pd.Timedelta(hours=8)
    np.testing.assert_array_equal(temperature(weather, idx, issue), [11., 21.])
    with pytest.raises(ValueError, match="Incomplete"):
        temperature(weather.dropna().iloc[1:], idx, issue)


@pytest.mark.parametrize("delay", DELAYS)
def test_forecast_indexes_target_start_not_end_and_repairs_crossings(delay):
    class FakeOutput(np.ndarray):
        def numpy(self):
            return np.asarray(self)

    class FakePipeline:
        def predict_quantiles(self, **kw):
            assert not kw["cross_learning"]
            assert kw["quantile_levels"] == QUANTILES
            assert kw["prediction_length"] == 49 + delay
            lead = np.arange(kw["prediction_length"])[:, None]
            result = (lead + np.array([-2, -1, -3, 0, 1, 2, 3]))[None].view(FakeOutput)
            return [result], None

    predictions, crossings = forecast(FakePipeline(), [{"target": np.array([1000.])}], delay)
    np.testing.assert_array_equal(predictions[:, 3], np.array(HORIZON_STEPS) + delay)
    assert crossings == len(HORIZON_STEPS)
    assert np.all(np.diff(predictions, axis=1) >= 0)


def test_wis_matches_interval_formulation():
    predictions = np.arange(1., 8.)[None]
    # y=9: absolute error 5; 50/80/90% widths 2/4/6, upper misses 4/3/2.
    expected = (.5 * 5 + .25 * 2 + 4 + .1 * 4 + 3 + .05 * 6 + 2) / 3.5
    assert wis(np.array([9.]), predictions) == pytest.approx(expected)


def test_missing_local_weights_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="invalid config"):
        weights(tmp_path)
    assert not list(tmp_path.iterdir())


def test_archived_forecasts_and_paired_scores():
    verify()
