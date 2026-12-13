import json

import pandas as pd
import pytest

from src.models.alert_audit import MODELS, REPORT, audit, build_report, top_k


def sample():
    target = pd.date_range("2026-04-03", periods=7, freq="30min", tz="UTC")
    return pd.DataFrame({
        "target": target, "issue": target - pd.Timedelta(hours=1),
        "final": [120, 125, 95, 110, 115, 120, 95],
        **{m: [9, 8, 1, 5, 6, 7, 2] for m in MODELS},
    })


def test_tie_break_uses_time_not_input_order_or_settlement():
    frame = sample().iloc[::-1].copy()
    frame["logistic"] = 0.5
    alert, tied_out = top_k(frame, "logistic", 2)
    assert set(frame.index[alert]) == {0, 1} and tied_out == 5
    frame["final"] = -frame.final
    assert top_k(frame, "logistic", 2)[0].equals(alert)
    with pytest.raises(ValueError):
        top_k(frame, "logistic", 8)


def test_censored_run_is_a_period_hit_not_a_verifiable_onset():
    result = audit(sample(), 95, budgets=(3, 4, 5, 7))
    rows = [r for r in result["results"] if r["model"] == "logistic"]
    assert result["left_censored_runs"] == 1 and result["positive_periods"] == 5
    assert all(r["known_onsets"] == 1 for r in rows)
    # First two periods are censored; the third pick is issued at onset, not before.
    assert rows[0]["true_alert_periods"] == 3
    assert [r["events_warned_before_start"] for r in rows] == [0, 1, 1, 1]
    assert [r["median_event_lead_minutes"] for r in rows] == [None, 30, 60, 60]
    assert rows[-1]["false_alert_periods"] == 2


def test_reproduce_all_pinned_april_results():
    actual = build_report()
    assert actual == json.loads(REPORT.read_text(encoding="utf-8"))
    assert actual["matched_periods"] == 1440 and actual["positive_periods"] == 834
    assert len(actual["results"]) == 9
    for row in actual["results"]:
        assert row["true_alert_periods"] + row["false_alert_periods"] == row["k"]
        assert row["known_onsets"] == 101
