from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.v4 import events


def example():
    # The initial high is already in progress in May. The next two highs start
    # inside the window. The 20% rule is already on before the first new onset.
    return pd.DataFrame({
        "target_start_utc": pd.date_range(events.START - events.SLOT, periods=7, freq=events.SLOT),
        "actual_mw": [1836., 1836., 100., 1836., 2000., 0., 1900.],
        "policy_mw": 1800.,
        "p50": [1830., 1836., 1800., 1840., 1850., 1835., 1837.],
        "risk": [.7, .7, .2, .5, .1, .0, .2],
    })


def test_no_future_scores_or_labels_enter_decisions():
    frame = example()[["risk", "policy_mw", "p50"]]
    for i in range(1, len(frame)):
        prefix = events.alarms(frame.iloc[:i])
        for name, decision in events.alarms(frame).items():
            np.testing.assert_array_equal(prefix[name], decision[:i])
    assert events.alarms(frame)["risk_50"].tolist() == [True, True, False, True, False, False, False]


def test_initial_run_exact_onset_edge_and_asymmetric_cost():
    rows = {r["rule"]: r for r in events.score_cell(example())}
    assert rows["policy"]["precision"] is None and rows["policy"]["cost_4"] == 16
    assert rows["v4_median"]["cost_1"] == 0
    assert rows["risk_50"]["starts_missed"] == 1
    rule = rows["risk_20"]
    assert (rule["n"], rule["high_n"], rule["tp"], rule["fp"], rule["fn"]) == (6, 4, 3, 1, 1)
    assert rule["precision"] == rule["recall"] == .75
    assert rule["starts_caught"] == rule["starts"] == 2
    assert rule["aligned_edges"] == 1
    assert rule["cost_1"] == 2 and rule["cost_4"] == 5 and rule["ratio_4"] == 5 / 16
    assert [b["n"] for b in events.reliability(example())] == [2, 2, 2]


def test_bad_windows_clocks_delays_and_label_mismatches(monkeypatch):
    monkeypatch.setattr(events, "STOP", events.START + 6 * events.SLOT)
    frame = example()
    frame["target_end_utc"] = frame.target_start_utc + events.SLOT
    rows = pd.concat([
        frame.assign(horizon_hours=h / 2, delay_slots=d,
                     issue_utc=frame.target_start_utc - h * events.SLOT)
        for h, d in product(events.HORIZON_STEPS, range(8))
    ], ignore_index=True)
    assert len(list(events.cells(rows))) == 32
    with pytest.raises(ValueError, match="window"):
        list(events.cells(rows.iloc[1:]))
    with pytest.raises(ValueError, match="four leads"):
        list(events.cells(rows[rows.delay_slots > 0]))
    for col, value, error in (("actual_mw", 10, "Unmatched labels"),
                              ("risk", 1.1, "prediction"),
                              ("issue_utc", events.START, "clock")):
        bad = rows.copy()
        bad.loc[0, col] = value
        with pytest.raises(ValueError, match=error):
            list(events.cells(bad))


def test_saved_winter_results_reconcile():
    scores, bands = events.evaluate(events.load_cases())
    assert len(scores) == 128 and len(bands) == 96
    assert scores.n.eq(4416).all() and scores.high_n.eq(799).all()
    assert scores.starts.eq(121).all()
    assert (scores.tp + scores.fp).equals(scores.alerts)
    assert (scores.tp + scores.fn).equals(scores.high_n)
    assert (scores.starts_caught + scores.starts_missed).equals(scores.starts)
    assert bands.groupby(events.KEYS).n.sum().eq(4416).all()
    primary = scores[(scores.horizon_hours == 6) & (scores.delay_slots == 5)]
    assert primary.cost_4.tolist() == [1578, 809, 859, 673]
    for actual, name in ((scores, "v4_events.csv"), (bands, "v4_events_reliability.csv")):
        saved = pd.read_csv(events.OUT / name)
        pd.testing.assert_frame_equal(actual, saved, check_dtype=False, rtol=1e-8, atol=1e-10)
