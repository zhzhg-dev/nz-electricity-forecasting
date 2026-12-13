"""Check that post-fit data cannot revise a forecast that has already been issued."""

import numpy as np
import pandas as pd
import pytest

from src.models.neural_challenger import FIT_END, HORIZON_STEPS, SLOT, examples, neural_forecasts, training_mask


def sample():
    index = pd.date_range(FIT_END - 800 * SLOT, periods=980, freq=SLOT, tz="UTC")
    t = np.arange(len(index))
    demand = pd.Series(1300 + np.sin(t / 9) * 150 + t * 0.02, index=index)
    demand.iloc[[33, 87, 444, 809]] = np.nan
    return demand


def test_all_leads_use_completed_load_even_for_daily_analogue():
    demand = sample()
    issue = FIT_END + 25 * SLOT
    changed = demand.copy()
    changed.loc[issue:] += 1000
    x, anchors, labels = examples(demand)
    new_x, new_anchors, _ = examples(changed)
    pd.testing.assert_frame_equal(x.loc[:issue], new_x.loc[:issue])
    pd.testing.assert_frame_equal(anchors.loc[:issue], new_anchors.loc[:issue])
    assert x.at[issue, "lag_1"] == demand.at[issue - SLOT]
    for h in HORIZON_STEPS:
        assert labels.at[issue, h] == demand.at[issue + h * SLOT]
    train = training_mask(labels)
    assert labels.index[train].max() + 49 * SLOT == FIT_END
    assert not train.loc[demand.index[444] - SLOT]


def test_fixed_seed_ensemble_is_reproducible_and_cannot_fit_future_data():
    demand = sample()
    original = neural_forecasts(demand)
    assert original.index.equals(demand.index)
    assert original.columns.tolist() == [1, 2, 12, 48]
    assert np.isfinite(original.to_numpy()).all()
    changed = demand.copy()
    changed.loc[FIT_END:] = 9000
    replay = neural_forecasts(changed)
    pd.testing.assert_frame_equal(original.loc[:FIT_END], replay.loc[:FIT_END], check_exact=True)
    assert not original.iloc[-1].equals(replay.iloc[-1])


def test_invalid_grid_and_empty_fit_history_fail_explicitly():
    demand = sample()
    with pytest.raises(ValueError, match="half-hour grid"):
        neural_forecasts(demand.drop(index=demand.index[51]))
    with pytest.raises(ValueError, match="Insufficient completed"):
        neural_forecasts(demand.loc[FIT_END:])
