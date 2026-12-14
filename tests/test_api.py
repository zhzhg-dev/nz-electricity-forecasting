"""Optional HTTP contract; the container job also checks a real fitted model over TCP."""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from src import api
from src.smoke import sample


def test_api_bad_inputs_and_valid_clock(monkeypatch):
    client = TestClient(api.app)
    request = sample()
    monkeypatch.setattr(api, "active", lambda: ("test", {}, {}))
    monkeypatch.setattr(api, "predict", lambda bundle, values: [{"latest": values.iloc[-1]}])
    assert client.get("/health").json()["version"] == "test"
    assert client.get("/v1/model").json()["history_slots"] == 1345
    assert client.post("/v1/forecast", json=request).json()["forecasts"][0]["latest"] == request["values_mw"][-1]
    for change in ({"values_mw": request["values_mw"][1:]}, {"region": "NZ"},
                   {"issue_utc": "2026-11-15T00:00:00"}, {"history_start_utc": request["issue_utc"]},
                   {"values_mw": [-2] + request["values_mw"][1:]}, {"model_path": "remote"}):
        assert client.post("/v1/forecast", json={**request, **change}).status_code == 422
