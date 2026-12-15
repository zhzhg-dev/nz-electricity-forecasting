"""Synthetic contract fixtures only. No third-party predictions are published."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from src.v5 import benchmark as b


NOW = pd.Timestamp("2026-12-01T00:00:00Z")
ROW = dict(provider="Fixture", **b.SPEC, target_start_utc="2025-12-31T17:00:00Z",
           provider_issue_utc="2025-12-31T10:40:00Z", published_utc="2025-12-31T10:41:00Z",
           first_received_utc="2025-12-31T10:43:00Z", version="r1",
           source_sha256=sha256(b"fixture").hexdigest(), forecast_mw=1150)


def raw(*rows):
    return pd.DataFrame(rows, columns=b.COLUMNS).to_csv(index=False).encode()


def test_latest_known_revision_not_late_reissue_or_receipt():
    valid = dict(ROW, version="r2", published_utc="2025-12-31T10:52:00Z",
                 first_received_utc="2025-12-31T10:55:00Z", forecast_mw=940)
    late = dict(valid, version="r3", published_utc="2025-12-31T10:54:00Z",
                first_received_utc="2025-12-31T10:55:01Z", forecast_mw=890)
    delayed = dict(late, target_start_utc="2025-12-31T17:30:00Z",
                   first_received_utc="2025-12-31T11:26:00Z")
    info, panel = b.evaluate(raw(late, valid, delayed, ROW, ROW), "Fixture", now=NOW)
    assert len(panel) == info["scheduled"] == 16008
    assert info["paired"] == 1 and info["late_only"] == 1 and info["missing"] == 16006
    assert info["status"] == "partial" and info["metrics"]["paired_95_mw"] is None
    assert info["late_versions"] == 2 and info["superseded_versions"] == 1
    assert panel.version.iloc[0] == "r2"
    assert panel.status.iloc[1] == "late_only" and np.isnan(panel.forecast_mw.iloc[1])
    assert info["metrics"]["provider_mae_mw"] == abs(940 - panel.actual_mw.iloc[0])


@pytest.mark.parametrize("change", [
    {"provider": "Other"}, {"scope":"W_GD_C:NZ"}, {"unit":"GWh"},
    {"measure":"instantaneous"}, {"period_minutes":60}, {"source_sha256":"missing"},
    {"forecast_mw":"inf"}, {"forecast_mw":-1}, {"version":"=1+1"},
    {"target_start_utc":"2025-12-31T17:10:00Z"},
    {"target_start_utc":"2026-12-01T00:00:00Z"},
    {"published_utc":"2025-12-31T10:05:00Z"},
    {"first_received_utc":"2026-12-02T01:00:00Z"},
    {"provider_issue_utc":"2025-12-31T10:40:00"},
    {"provider_issue_utc":"2025-12-31T10:40:00+13:00"},
])
def test_reject_incompatible_sources(change):
    with pytest.raises(ValueError):
        b.validate(raw({**ROW, **change}), "Fixture", NOW)


def test_conflicting_revisions_and_empty_archive():
    for change in (dict(forecast_mw=900), dict(version="r2")):
        with pytest.raises(ValueError, match="Conflicting"):
            b.validate(raw(ROW, dict(ROW, **change)), "Fixture", NOW)
    info, panel = b.evaluate(raw(), "Fixture", now=NOW)
    assert info["status"] == "no_pairs" and info["metrics"] is None
    assert panel.status.eq("missing").all()


def test_full_denominator_and_subtraction_direction():
    grid = b.primary(b.PRIMARY.read_bytes())
    feed = pd.DataFrame(ROW, index=grid.index)
    feed[b.TARGET] = grid[b.TARGET]
    for col in (b.ISSUED, b.PUBLISHED, b.SEEN):
        feed[col] = grid.cutoff_utc
    info, _ = b.evaluate(feed.to_csv(index=False).encode(), "Fixture", now=NOW)
    assert info["status"] == "complete" and info["coverage"] == 1
    expected = (grid.p50-grid.actual_mw).abs() - (1150-grid.actual_mw).abs()
    assert info["metrics"]["v5_minus_provider_mae_mw"] == pytest.approx(expected.mean())
    assert len(info["metrics"]["paired_95_mw"]) == 2
