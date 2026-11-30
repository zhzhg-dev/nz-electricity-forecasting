from datetime import date
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src.ingestion.prss import collect, read_final, read_prss, trading_start
from src.models.prss_benchmark import budget_cutoff, event_metrics, make_replay
from src.models.prss_benchmark import evaluate, local_midnight
from threadpoolctl import threadpool_limits


def test_dst_periods_distinguish_two_occurrences():
    result = trading_start(pd.Series(["05/04/2026"] * 2), pd.Series([5, 7]))
    assert result.iloc[1] - result.iloc[0] == pd.Timedelta(hours=1)
    assert result.dt.tz_convert("Pacific/Auckland").dt.hour.tolist() == [2, 2]
    with pytest.raises(ValueError):
        trading_start(pd.Series(["27/09/2026"]), pd.Series([47]))


def test_archive_to_replay_uses_only_released_node_vintages(tmp_path):
    path = tmp_path / "schedules.zip"
    with ZipFile(path, "w") as z:
        z.writestr("PRSS.csv",
                   "OTA2201,12/01/2026,21,75,12/01/2026 08:03:00,A\n"
                   "OTA2201,12/01/2026,21,80,12/01/2026 08:33:00,A\n"
                   "OTA2201,12/01/2026,21,200,12/01/2026 08:55:00,A\n"
                   "HAY2201,12/01/2026,21,999,12/01/2026 08:33:00,A\n")
    price_file = tmp_path / "final.csv"
    price_file.write_text("TradingDate,TradingPeriod,PointOfConnection,DollarsPerMegawattHour\n"
                          "2026-01-12,21,OTA2201,92.5\n2026-01-12,21,HAY2201,1234\n")
    out = make_replay(read_prss(path, "OTA2201"), read_final(price_file, "OTA2201"),
                      date(2026, 1, 12), date(2026, 1, 13))
    match = out.iloc[20]
    assert len(out) == 48 and out.prss.notna().sum() == 1
    assert (match.prss, match.revision, match.age_minutes, match.final) == (80, 5, 27, 92.5)
    assert match.target - match.issue == pd.Timedelta(hours=1)


def test_validation_alert_budget_and_event_start():
    scores = np.array([1, 2, 9, 9, 10])
    assert (scores >= budget_cutoff(scores, 7, 2)).sum() == 1
    t = pd.date_range("2026-04-01", periods=6, freq="30min", tz="UTC")
    test = pd.DataFrame({"target": t, "issue": t - pd.Timedelta(hours=1),
                         "final": [1, 100, 110, 120, 1, 150]})
    alarm = pd.Series([False, False, True, True, False, False])
    assert event_metrics(test, alarm, 80) == {
        "actual_event_count": 2, "events_warned_before_start": 1, "median_event_lead_minutes": 30,
    }


def test_collect_requests_official_month_url_and_parses_observed_seven_fields(tmp_path, monkeypatch):
    forecasts = tmp_path / "PRSS20260405.zip"
    with ZipFile(forecasts, "w") as z:
        z.writestr("PRSS20260405000300.csv", "ABY0111,05/04/2026,1,177.42,05/04/2026 00:03:00,A,0\r\n")
    finals = tmp_path / "202604_FinalEnergyPrices.csv"
    finals.write_text("TradingDate,TradingPeriod,PointOfConnection,DollarsPerMegawattHour\n"
                      "2026-04-05,1,ABY0111,178\n")

    def local_fetch(url, cache, client):
        if url.endswith("/ByMonth/202604_FinalEnergyPrices.csv"):
            return finals, {"url": url}
        if url.endswith("/2026/PRSS20260405.zip"):
            return forecasts, {"url": url}
        assert url.endswith("/2026/PRSS20260404.zip")
        return None, {"url": url, "status": 404}

    monkeypatch.setattr("src.ingestion.prss.fetch", local_fetch)
    schedules, prices, sources = collect(date(2026, 4, 5), date(2026, 4, 6), "ABY0111", tmp_path)
    assert len(schedules) == len(prices) == 1 and len(sources) == 3
    assert schedules.prss.iat[0] == 177.42 and prices.final.iat[0] == 178
    assert schedules.run.iat[0] == pd.Timestamp("2026-04-04 11:03Z")


def test_heldout_prices_do_not_change_any_predictions_or_operating_points():
    start, valid, test, stop = (date(2026, 1, d) for d in (1, 12, 24, 31))
    target = pd.date_range(local_midnight(start), local_midnight(stop), inclusive="left", freq="30min")
    i = np.arange(len(target))
    forecast = pd.DataFrame({"target": target, "run": target - pd.Timedelta(minutes=90),
                             "prss": 15 + i % 17})
    forecast = pd.concat([forecast, forecast.assign(run=forecast.run - pd.Timedelta(minutes=30),
                                                    prss=forecast.prss - i % 5)])
    final = pd.DataFrame({"target": target, "final": 12 + i % 29})
    replay = make_replay(forecast, final, start, stop)
    changed = replay.copy()
    changed.loc[changed.target.ge(local_midnight(test)), "final"] = -10
    with threadpool_limits(limits=1):
        summary, scores = evaluate(replay, valid, test, stop)
        changed_summary, changed_scores = evaluate(changed, valid, test, stop)
    assert summary["price_threshold_nzd_mwh"] == changed_summary["price_threshold_nzd_mwh"]
    assert summary["test_paired_spike_periods"] > 0 and changed_summary["test_paired_spike_periods"] == 0
    assert set(summary["models"]) == {"official_prss_rank", "logistic", "hist_gradient_boosting"}
    for name, metrics in summary["models"].items():
        assert changed_summary["models"][name]["ap"] is None
        assert metrics["cutoff"] == changed_summary["models"][name]["cutoff"]
        pd.testing.assert_series_equal(scores[name], changed_scores[name])
        pd.testing.assert_series_equal(scores[name + "_alert"], changed_scores[name + "_alert"])
