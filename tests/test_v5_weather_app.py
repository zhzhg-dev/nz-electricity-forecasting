from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.v5_weather import _read


ROOT = Path(__file__).resolve().parents[1]


def test_weather_replay_controls():
    view = AppTest.from_string(
        f"from app.v5_weather import show\nfrom pathlib import Path\nshow(Path({str(ROOT)!r}))",
        default_timeout=20,
    ).run()
    assert not view.exception
    assert "07:30 NZST" in view.caption[1].value
    assert view.dataframe[0].value.iloc[-1]["MAE (MW)"] == 38.80
    view.selectbox[0].select_index(1)
    view.selectbox[2].select_index(1)
    view.run()
    assert not view.exception
    assert view.dataframe[0].value.iloc[-1]["MAE (MW)"] == 50.80


@pytest.mark.parametrize("day,size", [("2026-04-05", 50), ("2026-09-27", 46)])
def test_local_clock_labels(day, size):
    path = ROOT / "reports" / "v5_weather_predictions.csv.gz"
    frame = _read(path, path.stat().st_mtime_ns)
    chosen = frame[(frame.day.astype(str) == day) & (frame.model == "weather")]
    assert len(chosen) == chosen.clock.nunique() == size
