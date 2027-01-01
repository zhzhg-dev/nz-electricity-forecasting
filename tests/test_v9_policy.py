"""Synthetic onset labels for causal notification and calibration checks."""
import numpy as np
import pandas as pd
import pytest

from src.v9.policy import choose, pulses


def _issues(n):
    return pd.date_range("2025-04-05 13:00", periods=n, freq="30min", tz="UTC")


def test_cooldown_resets_only_after_one_slot_or_gap():
    issues = _issues(10).delete(5)
    scores = np.array([.5, .8, .8, .8, .5, .5, np.nan, .5, .9])
    result = pulses(issues, scores, .5)
    assert result.dtype == bool
    assert result.tolist() == [True, False, True, False, True, True, False, True, False]
    for end in range(1, len(issues)):
        assert np.array_equal(pulses(issues[:end], scores[:end], .5), result[:end])


def test_unlabelled_notification_blocks_next_true_onset():
    threshold, sweep = choose(_issues(3), [.6, .881, .5], [np.nan, 1, 0], 0)
    table = sweep.set_index("threshold")
    assert threshold == .881
    assert table.loc[.5, "tp"] == 0 and table.loc[.5, "fp"] == 1
    assert not table.loc[.5, "eligible"]
    assert table.loc[.6, "tp"] == table.loc[.6, "fp"] == 0
    assert table.loc[.601, "tp"] == 1 and table.loc[.601, "eligible"]


def test_budget_then_counts_then_highest_threshold():
    issues = _issues(5)
    scores = [1., 0., .7, 0., .333]
    labels = [1., 0., 0., 0., 1.]
    assert choose(issues, scores, labels, 0)[0] == 1.
    assert choose(issues, scores, labels, 1)[0] == .333
    # Equal TP: at .8 a spurious notification appears, whereas .6 avoids it.
    assert choose(_issues(4), [.6, .8, .8, .8], [1, 0, np.nan, 1], 2)[0] == .6
    assert choose(_issues(2), [1., 1.], [0., np.nan], 2)[0] == 1.001


def test_grid_matches_independent_replay_including_tie_breaks():
    issues = _issues(24).delete([5, 8])
    rng = np.random.default_rng(911)
    scores = rng.choice([0., .001, .23, .456, .99, 1., np.nan], size=len(issues))
    labels = rng.choice([0., 1., np.nan], size=len(issues))
    best, sweep = choose(issues, scores, labels, 3)
    assert np.array_equal(sweep.threshold, np.arange(1, 1002)/1000)
    for row in sweep.itertuples():
        last = None
        tp = fp = 0
        for issue, score, label in zip(issues, scores, labels):
            if score >= row.threshold and (last is None or issue-last > pd.Timedelta("30min")):
                last = issue
                tp += label == 1
                fp += label == 0
        assert (row.tp, row.fp, row.eligible) == (tp, fp, fp <= 3)
    accepted = sweep[sweep.eligible].sort_values(
        ["tp", "fp", "threshold"], ascending=[False, True, False])
    assert best == accepted.iloc[0].threshold


def test_invalid_inputs_are_not_missing_outcomes():
    idx = _issues(3)
    for bad in (idx[::-1], idx[[0, 1, 1]], idx.tz_localize(None), idx+pd.Timedelta("1min")):
        with pytest.raises(ValueError, match="UTC"):
            pulses(bad, [0., .1, .4], .1)
    with pytest.raises(ValueError, match="probabilities"):
        pulses(idx, [np.inf, 0., 1.], .2)
    with pytest.raises(ValueError, match="binary"):
        choose(idx, [.1, .2, .3], [.1, 1., 0.], 0)
    with pytest.raises(ValueError, match="budget"):
        choose(idx, [.1, .2, .3], [0., 1., 0.], -1)
