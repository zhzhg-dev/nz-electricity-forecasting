"""Contracts for replay timing, missing data, alert budgets and published numbers."""
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from src.ingestion.nodal_study import MANIFEST, NODES, archives, read_nodes, read_prices
from src.models.nodal_study import (
    CAP, HALF_HOUR, HORIZON, LOOKBACK, METHODS, PREDICTIONS, PRICE_MATURITY, REPORT, TEST, WEEK,
    UNCERTAINTY, bootstrap_ap, cap_alerts, day_weights, load_panel, local_midnight,
    prepare, score_month, summarize, warned_onsets,
)


def test_shared_nodal_scan_and_dst(tmp_path):
    path = tmp_path / "schedules.zip"
    with ZipFile(path, "w") as z:
        z.writestr("a.csv",
                   '"OTA2201",05/04/2026,5,100,05/04/2026 00:03:00,A,0\n'
                   "HAY2201,05/04/2026,7,101,05/04/2026 00:33:00,A,0\n"
                   "BEN2201,05/04/2026,7,102,05/04/2026 02:03:00,A,0\n"
                   "OTHER,05/04/2026,1,999,05/04/2026 00:03:00,A,0\n")
        z.writestr("b.csv", "BEN2201,05/04/2026,7,103,05/04/2026 01:03:00,A,0\n")
    schedules = read_nodes(path)
    assert schedules.node.tolist() == list(NODES)
    assert schedules.prss.tolist() == [100, 101, 103]
    assert schedules.target.iat[1] - schedules.target.iat[0] == pd.Timedelta(hours=1)
    final = tmp_path / "settlements.csv"
    final.write_text("TradingDate,TradingPeriod,PointOfConnection,DollarsPerMegawattHour\n"
                     "2026-04-05,5,OTA2201,101\n2026-04-05,7,BEN2201,93\n"
                     "2026-04-05,6,OTHER,999\n")
    assert read_prices(final).final.tolist() == [101, 93]


def test_level_ends_at_mature_price_and_never_bridges_a_gap():
    n = LOOKBACK + 500
    t = pd.date_range("2026-01-01", periods=n, freq=HALF_HOUR, tz="UTC")
    data = pd.DataFrame({"node": "node", "target": t, "issue": t - HORIZON,
                         "prss": 25, "final": np.arange(n, dtype=float)})
    last_issue = data.issue.iat[-1]
    matured = data.target + HALF_HOUR + PRICE_MATURITY <= last_issue
    expected = data.final[matured].tail(LOOKBACK).quantile(.95)
    data.loc[~matured, "final"] = 100000
    assert prepare(data).level.iat[-1] == pytest.approx(expected)
    data.loc[data.index[matured][-1], "final"] = np.nan
    assert pd.isna(prepare(data).level.iat[-1])
    with pytest.raises(ValueError, match="regular"):
        prepare(data.drop(index=10))


def test_refit_and_scores_ignore_unmatured_and_missing_outcomes():
    panel = load_panel()
    start = local_midnight(TEST)
    stop = start + pd.Timedelta(hours=1)
    data = panel.loc[panel.node.eq("OTA2201") & panel.target.lt(stop)].copy()
    # Rolling features advance at *every* issue, including the second of the month.
    unavailable = data.target + HALF_HOUR + PRICE_MATURITY > data.issue.max()
    changed = data.copy()
    changed.loc[unavailable, "final"] = -999
    changed.loc[changed.target.eq(start), "final"] = np.nan
    original, altered = prepare(data), prepare(changed)
    with threadpool_limits(limits=1):
        fit = score_month(original, start, stop)
        assert fit == score_month(altered, start, stop)
    assert fit["scored_n"] == 2
    for name in METHODS:
        assert original[name].tail(2).notna().all()
        pd.testing.assert_series_equal(original[name].tail(2), altered[name].tail(2))
    assert not altered.paired.iloc[-2]


def test_cap_does_not_reset_at_month_boundary_or_peek_at_future_scores():
    issue = pd.Series(pd.date_range("2025-12-24 22:30", periods=1250, freq=HALF_HOUR, tz="UTC"))
    score = pd.Series(np.arange(len(issue), dtype=float))
    cutoff, alarm = cap_alerts(issue, score)
    assert cutoff.iat[336] == pytest.approx(score[:336].quantile(.99))
    assert alarm[336:339].all() and not alarm[339:672].any() and alarm[672]
    assert pd.Series(alarm.to_numpy(), index=issue).rolling("7D").sum().max() == CAP
    score[600:] = np.nan
    later_cutoff, later_alarm = cap_alerts(issue, score)
    pd.testing.assert_series_equal(cutoff[:600], later_cutoff[:600])
    pd.testing.assert_series_equal(alarm[:600], later_alarm[:600])
    assert not later_alarm[600:].any()


def test_censored_onset_and_strict_pre_warning():
    n = 2000
    t = pd.date_range("2026-01-01", periods=n, freq=HALF_HOUR, tz="UTC")
    data = pd.DataFrame({"node": "node", "target": t, "issue": t - HORIZON,
                         "prss": 5, "final": np.zeros(n)})
    data.loc[n-10:, "final"] = [np.nan, 9, 0, 5, 5, 5, 0, 6, 6, 6]
    out = prepare(data)
    assert out.index[out.onset].tolist() == [n-7, n-3]
    alert = pd.Series(False, index=data.index)
    alert.iloc[[n-9, n-6, n-1]] = True
    # First spike follows an unknown; last warning arrives exactly at onset, not before.
    assert out.index[warned_onsets(out, alert)].tolist() == [n-7]


def test_bootstrap_repeated_days_preserves_ties_and_reference_precision():
    weights = day_weights(9, 15, 3, 2026)
    assert weights.shape == (16, 9)
    assert (weights[0] == 1).all() and (weights.sum(axis=1) == 9).all()
    scores = np.tile([1, 2, 2, 3, 2, 3], 3)
    y = np.tile([0, 1], 9)
    day = np.repeat(np.arange(9), 2)
    expected = [average_precision_score(y, scores, sample_weight=w[day]) for w in weights]
    np.testing.assert_allclose(bootstrap_ap(scores, y, day, weights), expected)


def test_published_report_reconciles_with_snapshot_and_all_issued_alerts():
    def check(expected_metrics, sample):
        # NumPy reduction order can vary across CPU architectures.
        actual = summarize(sample)
        models = actual.pop("models")
        assert actual == pytest.approx({k: v for k, v in expected_metrics.items() if k != "models"})
        for name in METHODS:
            assert models[name] == pytest.approx(expected_metrics["models"][name], abs=1e-12)

    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert [r["url"] for r in meta["archives"]] == archives()
    assert report["snapshot_sha256"] == meta["sha256"]
    panel = load_panel()
    rows = pd.read_csv(PREDICTIONS, parse_dates=["issue", "target", "run"], float_precision="round_trip")
    expected = panel.loc[panel.target.ge(local_midnight(TEST))].reset_index(drop=True)
    for col in ["node", "issue", "target", "final", "run"]:
        pd.testing.assert_series_equal(expected[col], rows[col])
    assert report["overall"]["grid"] == 365 * 48 * len(NODES)
    assert set(rows.season) == {"summer", "autumn", "winter", "spring"}
    check(report["overall"], rows)
    for node, df in rows.groupby("node"):
        check(report["by_node"][node], df)
        for refit in report["refits"][node]:
            last = pd.Timestamp(refit["last_train_target"]) + HALF_HOUR + PRICE_MATURITY
            assert last <= pd.Timestamp(refit["first_issue"])
        for name in METHODS:
            assert df[name].notna().equals(df.paired)
            alerts = df[name + "_alert"]
            assert not (alerts & ~df[name].gt(df[name + "_cutoff"])).any()
            assert pd.Series(alerts.to_numpy(), index=df.issue).rolling(WEEK).sum().max() <= CAP
            assert warned_onsets(df, alerts).equals(df[name + "_warned"])
        for season, group in df.groupby("season"):
            check(report["by_node_season"][node][season], group)
    for season, group in rows.groupby("season"):
        check(report["by_season"][season], group)
    diffs = pd.read_csv(UNCERTAINTY)
    assert len(diffs) == 12 and (diffs.valid_draws == diffs.draws).all()
    metrics = report["overall"]["models"]
    for row in diffs.itertuples():
        expected = metrics[row.model][row.metric] - metrics[row.reference][row.metric]
        assert row.delta == pytest.approx(expected)
        assert row.lower_95 <= row.upper_95
