"""Live schema contract exercised with in-memory, invented half-hour series only."""
import json

import pandas as pd
import pytest
import requests
import yaml

from src.config import PATHS
from src.models.registry import HISTORY
from src.v6 import offhost as check

ISSUE = pd.Timestamp("2026-12-26T10:30Z")
OPEN = ISSUE-check.MARGIN
SLOT = check.SLOT


def payload(tail=1, *, received=OPEN, length=HISTORY+48):
    index = pd.date_range(end=ISSUE-(tail+1)*SLOT, periods=length, freq=SLOT)
    return (pd.Series(1300., index=index), received, b"not public", "https://private.invalid/")


def run(fetch, *, anchor=OPEN, started=OPEN, finished=OPEN):
    stamps = iter([started, finished])
    return check.run(anchor, fetch=fetch, clock=lambda: next(stamps))


@pytest.mark.parametrize("tail,gate,model", [(1, "ready", "profile"), (7, "delayed", "profile"),
                                             (8, "review", "long_gap"), (12, "review", "long_gap"),
                                             (13, "blocked", "long_gap"), (36, "blocked", "long_gap"),
                                             (37, "blocked", "none")])
def test_independent_live_contract(tail, gate, model, tmp_path, monkeypatch):
    monkeypatch.setenv("NZ_PILOT_DIR", str(tmp_path))
    out = run(lambda **kw: payload(tail))
    assert out["state"] == "checked" and out["window"] == "in_window"
    assert (out["primary"], out["model"]) == (gate, model)
    assert out["last_mw"] == 1300 and out["tail_slots"] == tail
    assert pd.Timestamp(out["last_end_utc"]) == ISSUE-tail*SLOT
    if model == "none":
        assert "interval_mw" not in out
    else:
        assert out["interval_mw"] == sorted(out["interval_mw"])
        assert pd.Timestamp(out["target_utc"]) == ISSUE+12*SLOT
    public = check.summary(out)+json.dumps(out, allow_nan=False)
    assert "private.invalid" not in public and "not public" not in public
    assert not list(tmp_path.iterdir())


def test_deadline_frozen_before_dependency_setup_and_download():
    def fail(**kwargs):
        pytest.fail("unexpected request")

    assert run(fail, started=ISSUE, finished=ISSUE)["state"] == "late"
    for instant in (check.START-SLOT, check.END):
        assert run(fail, anchor=instant, started=instant, finished=instant)["state"] == "expired"
    for stamp in (OPEN, ISSUE):
        out = run(lambda **kw: payload(7, received=stamp), finished=ISSUE)
        assert out["state"] == "late" and pd.Timestamp(out["issue_utc"]) == ISSUE
        assert "interval_mw" not in out
    out = run(lambda **kw: payload(7), anchor=OPEN-check.MARGIN, started=OPEN-check.MARGIN)
    assert out["state"] == "checked" and out["window"] == "outside"



@pytest.mark.parametrize("error,state", [(requests.ReadTimeout, "unavailable"), (ValueError, "invalid")])
def test_fetch_errors_cannot_leak_remote_content(error, state):
    def fail(**kwargs):
        raise error("sensitive body")

    result = run(fail)
    assert result["state"] == state and result["error"] == error.__name__
    assert "sensitive body" not in json.dumps(result)+check.summary(result)


def test_bad_history_and_clock_fail_closed():
    for candidate in [payload(length=12), payload(received=OPEN-SLOT), payload(-1)]:
        assert run(lambda **kw: candidate)["state"] == "invalid"
    assert run(lambda **kw: payload(), finished=OPEN-SLOT)["state"] == "invalid"


@pytest.mark.parametrize("minutes", [-8, -2, 0, 1, 21])
def test_slow_runner_cannot_roll_into_another_slot(minutes):
    stamp = ISSUE+pd.Timedelta(minutes=minutes)

    def receive(**kw):
        assert minutes < 0
        return payload(received=stamp)

    result = check.run(stamp, fetch=receive, clock=lambda: stamp, scheduled=True)
    assert pd.Timestamp(result["issue_utc"]) == ISSUE
    assert result["state"] == ("late" if minutes >= 0 else "checked")


def test_public_only_read_only_bounded_workflow():
    workflow = yaml.safe_load((PATHS.root/".github/workflows/emi-check.yml").read_text(encoding="utf8"))
    assert workflow["permissions"] == {"contents": "read"}
    triggers = workflow.get("on", workflow.get(True))
    assert all(item["cron"].startswith("22,52 ") for item in triggers["schedule"])
    assert check.LEAD == pd.Timedelta(minutes=8)
    job = workflow["jobs"]["check"]
    assert "visibility == 'public'" in job["if"] and "fork == false" in job["if"]
    assert job["timeout-minutes"] == 4
    gate, *steps = job["steps"]
    for instant in (check.START, check.END):
        assert instant.isoformat()[:19] in gate["run"]
    assert all(step["if"] == "steps.window.outputs.active == 'true'" for step in steps)
    assert steps[0]["with"]["persist-credentials"] is False
    assert "upload-artifact" not in str(steps) and "secrets." not in str(steps)
    assert "--anchor" in steps[-1]["run"]
