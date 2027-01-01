"""Calendar, masking and routing regressions for the offline D comparison."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.v6 import long_gap
from src.v8 import experiment as exp, results, study


def loads():
    t = pd.date_range(boundary("2023-01-01"), boundary("2025-12-01"),
                      freq=SLOT, inclusive="left")
    return pd.Series(1200.+np.arange(len(t)) % 340, index=t)


def test_schedule_separates_missing_history_from_missing_truth():
    s = loads()
    t = boundary("2025-04-06")
    target = t+12*SLOT
    s.loc[target] = np.nan
    frame = exp.calendar(s, 2025)
    assert frame.index.is_unique and len(frame) == 16020
    assert frame.loc[t, "route"] == "direct" and pd.isna(frame.loc[t, "actual_mw"])
    assert frame.loc[t, "visible_through_utc"] == t-24*SLOT
    s.loc[t-25*SLOT] = np.nan
    assert exp.calendar(s, 2025).loc[t, "route"] == "missing_last"
    s.loc[target-pd.to_timedelta(7*np.arange(1, 5), unit="D")] = np.nan
    row = exp.calendar(s, 2025).loc[t]
    assert row.route == "no_weekly" and pd.isna(row.weekly)
    with pytest.raises(ValueError):
        exp.calendar(s.drop(target), 2025)


def test_four_designs_never_see_hidden_or_future_load():
    s = loads()
    t = pd.DatetimeIndex([boundary("2025-10-01")])
    i = s.index.get_indexer(t)

    def build():
        raw, _ = long_gap.design(s, i, exp.GAP)
        parts, _, _ = exp.blocks(s, t, raw)
        return {arm: exp.matrix(parts, arm) for arm in exp.ARMS}

    before = build()
    s.loc[t[0]-24*SLOT:] = 9000.
    after = build()
    for name in exp.ARMS:
        np.testing.assert_array_equal(before[name], after[name])
    n = before["D00"].shape[1]
    assert before["D10"].shape[1] == n+18
    assert before["D01"].shape[1] == n+4
    assert before["D11"].shape[1] == n+22


def test_transition_windows_are_28_calendar_days():
    targets = pd.date_range(boundary("2025-01-01"), boundary("2025-12-01"),
                            freq=SLOT, inclusive="left")
    labels = pd.Series(results.windows(targets), index=targets)
    assert (labels == "2025-04-06").sum() == 28*48+2
    assert (labels == "2025-09-28").sum() == 28*48-2
    assert labels.loc[boundary("2025-05-04")] == ""


def test_refuses_to_replace_a_report(tmp_path):
    with pytest.raises(SystemExit):
        study.main(["--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        study.main(["--ledger"])
