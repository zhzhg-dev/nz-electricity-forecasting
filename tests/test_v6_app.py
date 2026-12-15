"""Cloud decision views must agree with offline period ledgers."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.decisions import exposure_trace, read, sensitivity, slice_period, warnings_table, NAMES, PERIODS
from src.config import PATHS


def view(name):
    app = AppTest.from_file(str(PATHS.root/"app/streamlit_app.py"), default_timeout=40)
    app.query_params["view"] = name
    app.run()
    assert not app.exception
    return app


def test_warning_switch():
    app = view("warnings")
    assert app.dataframe[0].value.iloc[1]["Missed"] == 62
    app.selectbox[0].set_value("Winter 2026").run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[1]["Starts caught"] == "105 / 121"
    app.selectbox[2].set_value(50).run()
    assert app.dataframe[0].value.iloc[1]["Missed"] > 55
    assert len(app.get("download_button")) == 1


def test_exposure_switch():
    app = view("exposure")
    assert app.dataframe[0].value.loc["weather","Gross exposure (NZ$)"] == 220071
    app.selectbox[1].set_value(2.).run()
    assert not app.exception
    assert app.dataframe[0].value.loc["weather","Gross exposure (NZ$)"] == 440141
    app.selectbox[2].set_value("nhits").run()
    assert not app.exception
    assert len(app.dataframe[1].value) == 10


@pytest.mark.parametrize("period",PERIODS)
def test_chart_end_and_decisions_match_study(period):
    def artifacts(key):
        path = PATHS.reports/f"v6_{key}_predictions.csv.gz"
        a = read(path,path.stat().st_mtime_ns)
        summary = pd.read_csv(PATHS.reports/f"v6_{key}.csv")
        return slice_period(a,period), summary[summary.period == period].set_index("model")
    prices, exposure = artifacts("exposure")
    figure = exposure_trace(prices,.5)
    assert figure.data[0].y[-1] == pytest.approx(exposure.loc["weather","delta_vs_dry_nzd"]*.5)
    check = sensitivity(prices,2.)
    removed = prices[prices.day != check["best"]]
    assert check["without_day"] == pytest.approx(2*(removed.weather_nzd-removed.dry_nzd).sum())
    normal = prices[~prices.top_1pct]
    assert check["without_extremes"] == pytest.approx(2*(normal.weather_nzd-normal.dry_nzd).sum())
    panel, scores = artifacts("mix")
    actual = warnings_table(panel,.2).set_index("Model")["4:1 loss"].to_dict()
    assert actual == {NAMES[k]:v for k,v in scores.loss.items()}


def test_private_trial_never_appears_without_ledger(tmp_path,monkeypatch):
    from src.v6 import trial
    from contextlib import closing
    monkeypatch.setattr(trial, "ROOT",tmp_path)
    app = view("service")
    assert not any(t.value=="30-day field trial" for t in app.title)
    trial.initialise(tmp_path,pd.Timestamp("2026-01-01T12:35Z"))
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")):
        pass
    app = view("service")
    assert app.title[0].value == "30-day field trial"
    assert app.metric[0].value == "Not received"
    app.toggle[0].set_value(True).run()
    assert not app.exception and app.title[0].value == "Service readiness"
