"""Contracts for navigating the research views and inspecting individual periods."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.forward_view import price_timeline, readout
from src.config import ROOT
from src.models.alert_audit import BUDGETS, MODELS, load_scored_month, top_k


def test_shareable_studies_and_navigation():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=45)
    app.query_params["view"] = "studies"
    app.query_params["study"] = "annual_weather"
    app.run()
    assert not app.exception
    assert app.selectbox[0].value == "Archived weather"
    app.selectbox[0].set_value("Deep learning").run()
    assert app.query_params["study"] == ["deep_study"]
    app.radio[0].set_value("Price alerts").run()
    assert not app.exception
    assert app.query_params["view"] == ["prices"] and "study" not in app.query_params


@pytest.mark.parametrize("model", MODELS)
def test_price_markers_match_the_published_ranking(model):
    frame, threshold = load_scored_month()
    for k in BUDGETS:
        markers = price_timeline(frame, model, k, threshold).data[1:]
        alert, _ = top_k(frame, model, k)
        periods = sorted(pd.Timestamp(time) for trace in markers for time in trace.x)
        assert periods == frame.loc[alert, "target"].dt.tz_localize(None).tolist()
        assert sum(len(trace.y) for trace in markers if trace.name == "False alert") == (
            alert & frame.final.le(threshold)).sum()


def test_readout_uses_local_date_and_signed_error():
    sample = pd.Series(dict(issue_utc=pd.Timestamp("2026-11-14 11:30", tz="UTC"),
                            local_start=pd.Timestamp("2026-11-16 00:30", tz="Pacific/Auckland"),
                            actual_mw=1430, blend_mw=1413.4, blend_lower=1370, blend_upper=1450))
    html = readout(sample)
    assert "15 Nov, 00:30 NZDT" in html and "-16.6 MW" in html
    assert "1,413.4" in html and "1,370–1,450 MW" in html
