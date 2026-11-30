"""Guard the public app entry point and cross-horizon reference-time semantics."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_replay_and_legacy_price_score_share_correct_reference_time():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=45).run()
    assert not app.exception
    assert app.radio[0].value == "Demand forecast replay"
    assert app.selectbox[0].value == "2026"
    assert {m.label: m.value for m in app.metric}["Model MAE"] == "27.85 MW"
    app.selectbox[0].set_value("2025-H2").run()
    assert {m.label: m.value for m in app.metric}["Model MAE"] == "22.77 MW"
    app.selectbox[1].set_value(24.0).run()
    assert not app.exception
    assert "Baseline MAE" in {metric.label for metric in app.metric}

    app.radio[0].set_value("Legacy models and price spikes").run()
    app.selectbox[0].set_value("24 hours").run()
    assert not app.exception
    demand = pd.read_csv(ROOT / "data/processed/demand_predictions.csv", parse_dates=["target_timestamp_utc"])
    rows = demand[demand.horizon.eq("24 hours")].sort_values("target_timestamp_utc")
    spikes = pd.read_csv(ROOT / "data/processed/spike_predictions.csv", parse_dates=["target_timestamp_utc"])
    scores = spikes.set_index("target_timestamp_utc").spike_probability
    # Pick a saved row where using the demand target time changes the displayed score.
    target = rows.target_timestamp_utc.reset_index(drop=True)
    same_reference = target - pd.Timedelta(hours=23)
    matches = same_reference.map(scores).round(3).ne(target.map(scores).round(3))
    idx = int(target[matches & same_reference.isin(scores.index) & target.isin(scores.index)].index[0])
    app.selectbox[1].set_value(idx).run()
    assert not app.exception
    displayed = {m.label: m.value for m in app.metric}
    assert displayed["Model risk score"] == f"{scores.loc[same_reference.iloc[idx]]:.3f}"


def test_regional_comparison_reads_both_real_folds():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=45).run()
    app.radio[0].set_value("Regional model comparison").run()
    assert not app.exception
    assert app.dataframe[0].value.loc[6, "UNI · Neural network"] == 30.49
    app.selectbox[0].set_value("2024-07-01").run()
    assert not app.exception
    assert app.dataframe[0].value.loc[6, "UNI · Neural network"] == 36.61
