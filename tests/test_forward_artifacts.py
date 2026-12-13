"""Reconcile forward scores and saved time keys without refitting in every test."""
import numpy as np
import pandas as pd

from src.config import ROOT
from src.models.demand_v2 import SLOT, ZONE, boundary
from src.models.forward import DATES, history


def test_matched_forecast_artifacts_and_months():
    demand = history(ROOT / "data/snapshots")
    frame = pd.read_csv(ROOT / "data/processed/forward_predictions.csv.gz",
                        parse_dates=["issue_utc", "target_start_utc", "target_end_utc"])
    legacy = pd.read_csv(ROOT / "data/processed/demand_v2_predictions.csv.gz")
    metrics = pd.read_csv(ROOT / "reports/forward_metrics.csv")
    monthly = pd.read_csv(ROOT / "reports/forward_monthly.csv")
    assert len(metrics) == 8 and len(monthly) == 44
    assert not frame.duplicated(["issue_utc", "horizon_hours"]).any()
    assert len(frame) == metrics.n.sum()
    for row in metrics.itertuples():
        key, h = row.split, row.horizon_hours
        first, stop = map(boundary, DATES[key])
        lead = pd.Timedelta(hours=h)
        part = frame[(frame.split == key) & (frame.horizon_hours == h)]
        expected = demand[(demand.index >= first + lead) & (demand.index < stop)].dropna()
        assert len(part) == len(expected) == row.n
        assert pd.DatetimeIndex(part.target_start_utc).equals(expected.index)
        assert (part.issue_utc + lead == part.target_start_utc).all()
        assert (part.target_end_utc - part.target_start_utc == SLOT).all()
        assert part.calibration_count.between(336, 28 * 48).all()
        np.testing.assert_allclose(part.actual_mw, expected)
        np.testing.assert_allclose(part.blend_mw, part.tree_mw * (1 - row.weight) +
                                   part.neural_mw * row.weight, atol=1.1e-6, rtol=0)
        if first == boundary("2026-01-01"):
            old = legacy[(legacy.split == "2026") & (legacy.horizon_hours == h)]
            np.testing.assert_allclose(old.prediction_mw, part.tree_mw, atol=1.e-5, rtol=0)
        for name in ("baseline", "tree", "neural", "blend"):
            error = abs(part[name + "_mw"] - part.actual_mw).mean()
            np.testing.assert_allclose(error, getattr(row, name + "_mae"), atol=1.e-6)
        for band in ("tree", "rolling", "blend"):
            lo, hi = part[band + "_lower"], part[band + "_upper"]
            assert (hi >= lo).all()
            hit = part.actual_mw.between(lo, hi)
            penalty = (lo - part.actual_mw).clip(lower=0) + (part.actual_mw - hi).clip(lower=0)
            expected_score = (hi - lo + 20 * penalty).mean()
            np.testing.assert_allclose(expected_score, getattr(row, band + "_interval_score"), atol=2.e-5)
            np.testing.assert_allclose(hit.mean(), getattr(row, band + "_coverage"), atol=1.e-8)
            months = part.target_start_utc.dt.tz_convert(ZONE).dt.strftime("%Y-%m")
            saved = monthly[(monthly.split == key) & (monthly.horizon_hours == h)]
            np.testing.assert_allclose(hit.groupby(months).mean(), saved[band + "_coverage"], atol=1.e-8)
