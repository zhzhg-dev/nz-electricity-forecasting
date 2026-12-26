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
    assert any(h.value == "When does a live signal help?" for h in app.header)
    assert any("41.72 MW" in item.value for item in app.markdown)
    app.selectbox[-1].set_value("Always 100 MW high").run()
    assert not app.exception and any("44.75 MW" in item.value for item in app.markdown)
    assert not any(h.value == "Closing half-hour" for h in app.header)
    trial.initialise(tmp_path,pd.Timestamp("2026-01-01T12:35Z"))
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")):
        pass
    app = view("service")
    assert app.title[0].value == "30-day field trial"
    assert app.metric[0].value == "Not received"
    app.toggle[0].set_value(True).run()
    assert not app.exception and app.title[0].value == "Service readiness"


def test_private_app_keeps_blocked_and_shadow_separate(tmp_path, monkeypatch):
    from contextlib import closing
    from src.ingestion.vintages import record
    from src.v6 import trial

    due = pd.Timestamp("2026-12-24T10:00Z")
    plan = trial.initialise(tmp_path, due-trial.SLOT)
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setattr(trial.service, "now", lambda: due-trial.MARGIN)

    def receive(db, **kwargs):
        index = pd.date_range(end=due-18*trial.SLOT, periods=1345, freq=trial.SLOT)
        return record(db, pd.Series(1500., index=index), trial.service.now(), b"fixture", "test")

    monkeypatch.setattr(trial.collector, "ingest", receive)
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        trial.attempt_window(tmp_path, db, plan, due, lambda: False)
    monkeypatch.setattr(trial.service, "now", lambda: due)
    app = view("service")
    assert app.dataframe[0].value["blocked"].sum() == 1
    assert app.dataframe[0].value["eligible"].sum() == 0
    evidence = app.dataframe[-1].value
    assert evidence["Recorded"].sum() == evidence["Waiting"].sum() == 1
    assert evidence["Paired"].sum() == 0 and "Model MAE" not in evidence
    assert evidence.iloc[0]["Next lock (NZ)"] == "01 Jan 2027 05:30"
    assert any("Long-gap research estimates" in h.value for h in app.header)
    button = next(item for item in app.button if item.label == "Replay locked outcomes")
    button.click().run()
    assert not app.exception
    assert any("No usable pairs yet" in c.value for c in app.caption)
    assert any("Recent collection" in item.value for item in app.subheader)


def test_gap_evidence_keeps_missing_labels_out_of_the_error_columns():
    example = """
from app.decisions import gap_evidence_panel
scored = dict(recorded=3, pending=0, paired=3, paired_dates=2, missing_locked_label=0,
              next_lock_nz=None, mae_mw=40., seasonal_mae_mw=50., covered=2,
              model_minus_seasonal=dict(equal_date_delta_mw=5.))
missing = dict(recorded=1, pending=0, paired=0, paired_dates=0, missing_locked_label=1,
               next_lock_nz=None)
gap_evidence_panel(dict(by_version={"model":dict(total=dict(scored,recorded=4,missing_locked_label=1),
    by_target_hour_nz={"00":missing,"06":scored})}))
"""
    app = AppTest.from_string(example, default_timeout=30).run()
    assert not app.exception
    rows = app.dataframe[0].value
    assert pd.isna(rows.iloc[0]["Model MAE"]) and rows.iloc[0]["No label"] == 1
    assert rows.iloc[1]["Δ per date"] == 5 and rows.iloc[1]["Seasonal MAE"] == 50
    assert "Next lock (NZ)" not in rows


def test_grid_connection_check_is_not_training_data(tmp_path, monkeypatch):
    from contextlib import closing
    from src.v6 import grid_signal, trial

    instant = pd.Timestamp("2026-12-24T10:05Z")
    plan = trial.initialise(tmp_path, instant)
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setattr(trial.service, "now", lambda: instant)
    monkeypatch.setattr(grid_signal.transpower, "fetch", lambda clock: {
        "observed_utc": (instant-trial.MARGIN).isoformat(), "received_utc": instant.isoformat()})
    with closing(trial.service.open_pilot(tmp_path/"pilot.sqlite3")):
        grid_signal.configure(tmp_path, plan, True, trial.service.now)
    app = view("service")
    assert any(h.value == "Transpower signal check" for h in app.header)
    assert any("Connection check only" in item.value for item in app.markdown)
    assert any("0 of 96 verified pairs" in item.value for item in app.markdown)
    assert not any("Last comparison for" in item.value for item in app.markdown)
    assert not any(b.label == "Download paired evidence" for b in app.get("download_button"))


def test_operator_compares_common_slots_only_after_lock():
    example = """
from app.decisions import sensor_evidence_panel
from src.v6.grid_evidence import _scores, POINTS
import streamlit as st
rows = [(1,dict(zip(POINTS,(15,10,7,12,5)))), (2,dict(zip(POINTS,(20,10,9,15,8))))]
scored = st.checkbox("Locked", False)
clock = dict(ready=False, trainable=0, train_days=0, pending=2, missing_label=0,
             next_lock_utc='2026-12-31T11:00:00Z', earliest_ready_utc_from_existing=None)
metrics = dict(pending=0 if scored else 2, missing_label=0, **_scores(rows if scored else []))
evidence = dict(recorded=3, common=2, excluded={'no_current':1}, training=dict(current={'a:v':clock},direct={}),
                by_version={'direct:x:closing:y':metrics})
sensor_evidence_panel(dict(evidence=evidence, min_pairs=96, min_days=7))
"""
    app = AppTest.from_string(example, default_timeout=30).run()
    assert not app.exception
    assert len(app.dataframe) == 1
    assert "01 Jan 2027, 00:00 NZDT" in app.dataframe[0].value["Next label lock"][0]
    assert any("No matched score" in c.value for c in app.caption)
    assert any(b.label == "Download paired evidence" for b in app.get("download_button"))
    app.checkbox[0].check().run()
    assert not app.exception
    assert app.dataframe[1].value["Per slot"].tolist() == [-2., -7., -1.5]


def test_cached_output_has_no_delivery_claim_and_disappears_on_recovery():
    example = """
from app.decisions import outage_panel
import streamlit as st
estimate = dict(state="available", p50=1200., p05=1100., p95=1300., seasonal_mw=1175.,
                target_start_utc="2026-12-24T17:30Z",target_end_utc="2026-12-24T18:00Z",
                as_of_utc="2026-12-24T11:15Z",reference_utc="2026-12-24T11:30Z",
                last_end_utc="2026-12-24T02:30Z", tail_slots=18)
recovered = st.checkbox("Recovered")
outage_panel(dict(mode="diagnostic_only", transport=dict(consecutive_source_failures=3),
                  reduced_retries=not recovered, preview=dict(state="recovered") if recovered else estimate))
"""
    app = AppTest.from_string(example, default_timeout=30).run()
    assert not app.exception
    assert any("not issued" in v.value for v in app.subheader)
    assert any("06:30–07:00 NZDT" in s.value and "1,200 MW" in s.value for s in app.markdown)
    assert any("1,175 MW" in c.value for c in app.caption)
    app.checkbox[0].check().run()
    assert not app.exception and not app.subheader
    assert any("newer report" in s.value for s in app.info)


def test_private_closing_reading_is_distinct_from_sensor_correction():
    example = """
from app.decisions import current_panel
sample = dict(state='warming_up', prior_mw=1125., train_n=2, train_days=1, model_id='a', version='b')
latest = dict(issue_utc='2026-12-24T11:00Z', nowcast=sample)
scores = dict(by_version={'a:b':dict(baseline=dict(paired=0), corrected=dict(paired=0))},
              by_gap_version={})
current_panel(dict(latest=latest, nowcast=scores, min_pairs=96, min_days=7))
"""
    app = AppTest.from_string(example, default_timeout=30).run()
    assert not app.exception
    assert any("23:30–00:00" in m.value and "1,125 MW" in m.value for m in app.markdown)
    assert any("No sensor correction yet" in c.value for c in app.caption)
    assert any("No verified error yet" in c.value for c in app.caption)


def test_issue_and_target_clocks_never_share_denominators():
    example = """
from app.decisions import daypart_panel, outage_sensor_panel
target = dict(matured=36, paired=0, paired_dates=0)
issue = dict(scheduled=108, eligible=0, eligible_fraction=0., review=0,
             blocked=91, failed=17, no_attempt=0)
daypart_panel(dict(by_issue=dict(total=issue, bands={"00":issue}),
                   by_target=dict(total=target, bands={"06":target})))
outage_sensor_panel(dict(recorded=1, warming_up=1, withheld={}, pending=1, predicted=0,
                         paired=0, missing_label=0, by_version={"method:abc:closing:def":
                         dict(by_target={"06":dict(recorded=1, paired=0, dates=0)})}))
"""
    app = AppTest.from_string(example, default_timeout=30).run()
    assert not app.exception
    assert app.dataframe[0].value["Paired / mature"].tolist() == ["0 / 36"]
    assert app.dataframe[0].value["Model MAE"].isna().all()
    assert app.dataframe[1].value["Change"].isna().all()
    assert any("06:00–11:59" in s.value for s in app.markdown)
    app.radio[0].set_value("Issue time").run()
    assert not app.exception
    assert app.dataframe[0].value["Eligible / due"].tolist() == ["0 / 108"]
    assert app.dataframe[0].value["Eligible"].tolist() == ["0.0%"]
