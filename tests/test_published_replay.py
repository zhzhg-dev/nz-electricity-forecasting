"""Reconcile the shipped v2 replay against EMI without importing the training code."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT


STEP = pd.Timedelta(minutes=30)
ZONE = "Pacific/Auckland"
FIT_END = pd.Timestamp("2025-01-01", tz=ZONE)
CAL_END = pd.Timestamp("2025-07-01", tz=ZONE)
YEAR_END = pd.Timestamp("2026-01-01", tz=ZONE)
SPLITS = {"2025-H2": (CAL_END, YEAR_END), "2026": (YEAR_END, pd.Timestamp("2026-11-01", tz=ZONE))}
LEADS = (0.5, 1, 6, 24)
METHODS = ("fixed", "quantile", "calibrated")


@pytest.fixture(scope="module")
def published():
    history = pd.concat([
        pd.read_csv(ROOT / f"data/snapshots/uni_demand_{part}.csv.gz", parse_dates=["timestamp_utc"])
        for part in ("2023_2025", "2026_jan_oct")
    ]).set_index("timestamp_utc").demand_mw
    cases = pd.read_csv(
        ROOT / "data/processed/demand_v2_predictions.csv.gz",
        parse_dates=["issue_utc", "target_start_utc", "target_end_utc"],
    )
    scores = pd.read_csv(
        ROOT / "reports/demand_v2_metrics.csv", parse_dates=["first_target_utc", "last_target_utc"]
    )
    keys = ["split", "horizon_hours"]
    assert not cases.duplicated(["horizon_hours", "issue_utc"]).any()
    assert not cases[keys].isna().any().any()
    assert set(cases.groupby(keys).groups) == set(product(SPLITS, LEADS))
    scores = scores.set_index(keys + ["method"], verify_integrity=True).sort_index()
    assert set(scores.index) == set(product(SPLITS, LEADS, METHODS))
    return history, cases, scores


def historical_ramp(history, targets, lead):
    """Use timestamp lookups rather than the producer's row shifts."""
    last = targets - lead - STEP
    recent = history.reindex(last).to_numpy()
    weeks = pd.to_timedelta([7, 14, 21, 28], unit="D")
    past_targets = pd.DataFrame({w: history.reindex(targets - w).to_numpy() for w in weeks})
    past_starts = pd.DataFrame({w: history.reindex(last - w).to_numpy() for w in weeks})
    ramp = recent + (past_targets - past_starts).mean(axis=1)
    backup = past_targets.median(axis=1).fillna(pd.Series(history.ffill().reindex(last).to_numpy()))
    return ramp.fillna(backup).to_numpy(), ramp.isna().to_numpy()


@pytest.mark.parametrize("hours", LEADS)
def test_v2_all_published_periods_and_scores(published, hours):
    history, cases, scores = published
    lead = pd.Timedelta(hours=hours)
    # An origin must have both a published target and a usable reference forecast.
    targets = history.dropna().index
    issue = targets - lead
    ramp, fallback = historical_ramp(history, targets, lead)
    usable = (issue >= history.index.min()) & np.isfinite(ramp)
    training = usable & (targets + STEP <= FIT_END)
    calibration = usable & (issue >= FIT_END) & (targets + STEP <= CAL_END)
    cutoff = history.loc[targets[training]].quantile(0.95)
    previous = None
    for split, (first, stop) in SPLITS.items():
        eligible = (issue >= first) & (targets + STEP <= stop)
        matched = eligible & usable
        frame = cases[(cases.split == split) & (cases.horizon_hours == hours)].sort_values("issue_utc")
        assert pd.DatetimeIndex(frame.issue_utc).equals(issue[matched])
        assert pd.DatetimeIndex(frame.target_start_utc).equals(targets[matched])
        assert pd.DatetimeIndex(frame.target_end_utc).equals(targets[matched] + STEP)
        truth = history.loc[targets[matched]].to_numpy()
        np.testing.assert_array_equal(frame.actual_mw, truth)
        np.testing.assert_array_equal(frame.baseline_fallback, fallback[matched])
        np.testing.assert_allclose(frame.baseline_mw, ramp[matched], atol=5.1e-7, rtol=0)
        pred = frame.prediction_mw.to_numpy()
        lower, upper = frame.lower_mw.to_numpy(), frame.upper_mw.to_numpy()
        assert np.isfinite([pred, lower, upper]).all()
        assert ((lower <= pred) & (pred <= upper)).all()
        observed_high, forecast_high = truth >= cutoff, pred >= cutoff
        summary = scores.loc[(split, hours)]

        # Only the calibrated bounds are serialized. Recover other bands from the
        # reported widths, and verify their parameters stay fixed across splits.
        widths = summary.mean_width_mw
        radius = widths["fixed"] / 2
        padding = (widths["calibrated"] - widths["quantile"]) / 2
        assert radius > 0 and padding >= 0
        if previous is not None:
            np.testing.assert_allclose([radius, padding], previous, atol=1e-10, rtol=0)
        previous = [radius, padding]
        for method, lo, hi in (
            ("fixed", pred - radius, pred + radius),
            ("quantile", lower + padding, upper - padding),
            ("calibrated", lower, upper),
        ):
            row = summary.loc[method]
            assert row.first_target_utc == frame.target_start_utc.iloc[0]
            assert row.last_target_utc == frame.target_start_utc.iloc[-1]
            assert row.observations == len(frame) and row.eligible == eligible.sum()
            assert row.train_n == training.sum() and row.calibration_n == calibration.sum()
            assert row.baseline_fallback_n == fallback[matched].sum()
            assert row.high_cutoff_mw == cutoff
            assert row.high_load_n == observed_high.sum()
            assert row.predicted_high_load_n == forecast_high.sum()
            assert row.mae_mw == pytest.approx(np.abs(truth - pred).mean(), abs=1e-6)
            assert row.baseline_mae_mw == pytest.approx(np.abs(truth - ramp[matched]).mean(), abs=1e-9)
            covered = (lo <= truth) & (truth <= hi)
            assert row.coverage == pytest.approx(covered.mean(), abs=1e-12)
            assert row.high_load_coverage == pytest.approx(covered[observed_high].mean(), abs=1e-12)
            assert row.predicted_high_load_coverage == pytest.approx(
                covered[forecast_high].mean(), abs=1e-12
            )
            assert row.mean_width_mw == pytest.approx((hi - lo).mean(), abs=1e-6)
            # Six-decimal MW serialization, with 20x penalty outside the bounds.
            score = hi - lo + 20 * np.abs(truth - np.clip(truth, lo, hi))
            assert row.interval_score == pytest.approx(score.mean(), abs=1.2e-5)
