"""Audit delayed-input matrices and replay comparators without refitting models."""
import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.demand_v2 import HORIZON_STEPS, SLOT, features
from src.models.forward import history
from src.models.lag_study import DELAYS, HISTORY, START, masked_inputs
from src.models.neural_challenger import examples


@pytest.mark.parametrize("missing", DELAYS)
def test_vectorized_mask_matches_literal_service_windows(missing):
    grid = pd.date_range(START - HISTORY * SLOT, periods=HISTORY + 9, freq=SLOT)
    demand = pd.Series(np.random.default_rng(33).uniform(500, 1800, len(grid)), index=grid)
    issues = grid[HISTORY:]
    neural, anchors, trees = masked_inputs(demand, issues, missing)
    for issue in (issues[0], issues[-1]):
        one = demand.loc[issue - HISTORY * SLOT:issue].copy()
        # Hide the issue slot itself, plus k preceding slots as the delayed client does.
        one.iloc[-(missing + 1):] = np.nan
        expected, base, _ = examples(one)
        pd.testing.assert_series_equal(neural.loc[issue], expected.iloc[-1])
        pd.testing.assert_series_equal(anchors.loc[issue], base.iloc[-1])
        for h in HORIZON_STEPS:
            actual = trees[h].loc[issue]
            pd.testing.assert_series_equal(actual, features(one, h)[0].iloc[-1])


def test_latency_simulation_rejects_extra_gaps():
    grid = pd.date_range(START - HISTORY * SLOT, periods=HISTORY + 1, freq=SLOT)
    demand = pd.Series(1000., index=grid)
    demand.iloc[-3] = np.nan
    with pytest.raises(ValueError, match="complete history"):
        masked_inputs(demand, grid[-1:], 1)


def test_lag_table_matches_november_and_visible_history():
    table = pd.read_csv(PATHS.reports / "lag_study.csv").set_index(
        ["horizon_hours", "missing_slots"], verify_integrity=True
    )
    release = pd.read_csv(
        PATHS.processed / "forward_predictions.csv.gz",
        usecols=["split", "issue_utc", "horizon_hours", "actual_mw", "blend_mw", "tree_mw"],
        parse_dates=["issue_utc"],
    )
    demand = history(PATHS.root / "data/snapshots")
    assert len(table) == len(DELAYS) * len(HORIZON_STEPS)
    for h in HORIZON_STEPS:
        f = release[(release.split == "Nov 2026") & (release.horizon_hours == h / 2)]
        origin = pd.DatetimeIndex(f.issue_utc)
        actual = f.actual_mw.to_numpy()
        weeks = [pd.Timedelta(weeks=i) for i in range(1, 5)]
        analogues = [demand.loc[origin + h * SLOT - week].to_numpy() for week in weeks]
        prompt = table.loc[(h / 2, 0)]
        assert prompt.blend_mae == pytest.approx((f.blend_mw - actual).abs().mean(), abs=1e-6)
        assert prompt.tree_mae == pytest.approx((f.tree_mw - actual).abs().mean(), abs=1e-6)
        for missing in DELAYS:
            row = table.loc[(h / 2, missing)]
            assert row.n == len(f)
            assert row.served_mae == (row.seasonal_mae if missing else row.blend_mae)
            assert row.delta == pytest.approx(row.blend_mae - prompt.blend_mae, abs=2e-8)
            seen = origin - (1 + missing) * SLOT
            latest = demand.loc[seen].to_numpy()
            corrections = [
                target - demand.loc[seen - week].to_numpy()
                for week, target in zip(weeks[:3], analogues[:3])
            ]
            fallback = latest + np.mean(corrections, axis=0)
            for method, values in (
                ("lag_ramp", fallback), ("persistence", latest),
                ("seasonal", np.median(analogues, axis=0)),
            ):
                assert row[method + "_mae"] == pytest.approx(
                    np.abs(values - actual).mean(), abs=1e-8
                )
