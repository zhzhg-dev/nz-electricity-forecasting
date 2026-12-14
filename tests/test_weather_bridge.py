import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.weather_bridge import bridge, matched


def test_bridge_exact_counts_and_paired_differences():
    report = pd.read_csv(PATHS.reports / "weather_bridge.csv")
    pd.testing.assert_frame_equal(report, bridge(), atol=1.e-8, rtol=0)
    counts = report.set_index(["split", "horizon_hours"]).n.to_dict()
    assert counts == {
        ("Jan–Oct 2026", 6): 14580, ("Jan–Oct 2026", 24): 14544,
        ("Nov 2026", 6): 1428, ("Nov 2026", 24): 1392,
        ("Winter 2026", 6): 4416, ("Winter 2026", 24): 4416,
    }
    for ref in ("v3_no_weather", "v3"):
        expected = report.v3_auckland_mae_mw - report[ref + "_mae_mw"]
        np.testing.assert_allclose(expected, report["delta_vs_" + ref + "_mw"])


def test_bridge_rejects_duplicates_and_disagreement_on_measured_demand():
    issue = pd.Timestamp("2026-01-01T00:00Z")
    row = {"horizon_hours": 6, "issue_utc": issue, "actual_mw": 1000.}
    target = issue + pd.Timedelta(hours=6)
    forward = pd.DataFrame([dict(row, target_start_utc=target, blend_mw=900.)])
    annual = pd.DataFrame([dict(row, target_utc=target, lag_hours=8, no_weather_mw=950., auckland_mw=990.)])
    with pytest.raises(ValueError, match="Duplicate"):
        matched(forward, pd.concat([annual, annual]))
    with pytest.raises(ValueError, match="exact"):
        matched(forward, annual.assign(actual_mw=999.))
