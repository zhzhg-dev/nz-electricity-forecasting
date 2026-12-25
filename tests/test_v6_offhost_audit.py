"""Offline-only integration check readback: synthetic logs and isolated trial."""
from contextlib import closing
from io import StringIO
import json
from pathlib import Path
import subprocess

import pandas as pd
import pytest

from src.v5.service import open_pilot
from src.v6 import offhost_audit as qa, trial


DUE = pd.Timestamp("2026-12-24T12:00Z")
MIN = pd.Timedelta(minutes=1)


def marker(run="1", due=DUE, lead=3, state="checked", **fields):
    start = due-lead*MIN
    row = dict(format="nz-emi-check-v1", run_id=run, run_attempt="1", event="schedule",
               started_utc=start.isoformat(), issue_utc=due.isoformat(),
               finished_utc=(start+MIN/2).isoformat(), state=state)
    if state == "checked":
        row.update(received_utc=(start+MIN/4).isoformat(), primary="ready", model="profile")
    row.update(fields)
    return "test\tStep\t2026-12-24T12:00:00Z NZ_EMI_CHECK_V1="+json.dumps(row, separators=(",", ":"))


def test_late_health_is_separate_and_can_never_rescue_a_missed_issue():
    valid = [marker(str(i), state="late", lead=-2, error="runner_setup", health={"state": value})
             for i, value in enumerate(("reachable", "unavailable", "invalid"), 1)]
    bad = [marker("4", health={"state":"reachable"}),
           marker("5", state="late", lead=-2, error="runner_setup", health={"state":"PRIVATE"})]
    report = qa.audit([(None, valid+bad)])
    assert report["late"] == 3 and report["invalid_markers"] == 2
    assert report["late_probes"] == {"reachable":1, "unavailable":1, "invalid":1}
    assert report["trial_credit"] == report["received"] == report["checked"] == 0
    assert "PRIVATE" not in json.dumps(report)


def test_dedup_events_failure_and_late():
    rows = [marker(), marker(), marker(run_attempt="2", model="long_gap", primary="blocked"),
            marker("2", event="push", lead=7, model="none", primary="blocked"),
            marker("3", event="workflow_dispatch", state="invalid"),
            marker("4", state="late", lead=-2), marker("5", state="expired", lead=0),
            marker("local", event="local", state="unavailable")]
    out = qa.audit([(None, rows)])
    assert out["mode"] == "integration_qa_only" and out["trial_credit"] == 0
    assert "comparison" not in out
    assert out["attempted"] == 6 and out["duplicates"] == out["expired"] == 1
    assert out["checked"] == out["received"] == 3
    assert out["distinct_checked_issues"] == 1
    assert out["model_checks"] == out["in_window_receipts"] == 2
    assert out["long_gap"] == out["profile"] == out["early_receipts"] == 1
    assert out["late"] == 1 and out["failures"] == 2
    assert out["by_event"]["push"]["model_checks"] == 0
    assert out["by_event"]["workflow_dispatch"]["failures"] == 1
    assert out["by_event"]["schedule"]["checked"] == 2
    assert out["by_event"]["local"]["failures"] == 1


@pytest.mark.parametrize("fields", [
    dict(received_utc=None), dict(received_utc=DUE.isoformat()),
    dict(received_utc=(DUE-4*MIN).isoformat()), dict(received_utc=(DUE-MIN).isoformat()),
    dict(finished_utc=DUE.isoformat()), dict(started_utc=DUE.isoformat()),
    dict(finished_utc=(DUE-4*MIN).isoformat()), dict(issue_utc="2026-12-24T12:00:00"),
    dict(issue_utc=(DUE+MIN).isoformat()), dict(run_attempt=1), dict(lead=31),
    dict(model="other"), dict(primary="other"), dict(state="invalid", lead=-1),
    dict(format="other"), dict(event="local"), dict(event="fork"), dict(state="issued")])
def test_invalid_contract(fields):
    out = qa.audit([(None, [marker(**fields)])])
    assert out["invalid_markers"] == out["missing_logs"] == 1
    assert out["attempted"] == out["received"] == 0


def test_conflicting_attempt_excluded():
    out = qa.audit([(None, [marker(), marker(model="none"), marker(), marker("2")])])
    assert out["conflicting_attempts"] == 1
    assert out["checked"] == 1


def test_compare_distinct_elapsed_no_attempt_only(tmp_path, monkeypatch, capsys):
    plan = trial.Plan(DUE, "profile", "point")
    (tmp_path/"plan.json").write_text(json.dumps(plan.fields()), encoding="utf-8")
    ledger = tmp_path/"pilot.sqlite3"
    attempted = DUE+60*MIN
    with closing(open_pilot(ledger)) as db:
        db.execute("INSERT INTO attempts(issue, finished, state, reason) VALUES(?,?,?,?)",
                   (attempted.value, attempted.value, "failed", "source:Timeout"))
        db.commit()
    before = ledger.read_bytes()
    rows = [marker(lead=7), marker(run_attempt="2", lead=5.25), marker("2", due=DUE+30*MIN, lead=6),
            marker("3", due=DUE+30*MIN, event="push"), marker("4", due=attempted),
            marker("5", due=DUE+90*MIN, state="unavailable"), marker("local", due=DUE+90*MIN, event="local"),
            marker("6", due=DUE+120*MIN), marker("7", due=DUE-30*MIN)]
    diff = qa.audit([(None, rows)], root=tmp_path, now=DUE+91*MIN)["comparison"]
    assert diff["local_no_attempt"] == 3
    assert diff["all_remote"] == dict(distinct_issues=2, in_window_receipts=2,
                                     early_receipts_only=0, in_window_starts=1)
    assert diff["scheduled_only"] == dict(distinct_issues=2, in_window_receipts=1,
                                          early_receipts_only=1, in_window_starts=0)
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setattr(qa.sys, "stdin", StringIO(marker()))
    qa.main(["--compare-local"])
    assert "comparison" in json.loads(capsys.readouterr().out)
    assert ledger.read_bytes() == before


def test_stdin_and_files_never_echo_raw_logs(tmp_path, monkeypatch, capsys):
    sample = "unrelated PRIVATE\nNZ_EMI_CHECK_V1=PRIVATE\n"+marker(payload="PRIVATE")
    monkeypatch.setattr(qa.sys, "stdin", StringIO(sample))
    qa.main([])
    out = capsys.readouterr().out
    assert "PRIVATE" not in out and json.loads(out)["invalid_markers"] == 1
    path = tmp_path/"sample.txt"
    path.write_text(sample, encoding="utf-8")
    qa.main([str(path), str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["duplicates"] == report["checked"] == 1


def test_recent_binds_metadata_handles_missing_and_discards_cache(monkeypatch, capsys):
    calls, cache = [], []
    gh = "C:/GitHub CLI/gh.exe"

    def fake(args, **kwargs):
        calls.append(args)
        assert kwargs["shell"] is False and kwargs["timeout"] > 0
        assert kwargs["env"]["GH_HOST"] == "github.com"
        assert args[:2] == [gh, "run"]
        assert args[-2:] == ["--repo", "zhzhg-dev/nz-electricity-forecasting"]
        cache.append(Path(kwargs["env"]["GH_CACHE_DIR"]))
        assert cache[-1].is_dir()
        if args[2] == "list":
            assert args[3:-2] == ["--workflow", "emi-check.yml", "--branch", "main", "--status",
                                  "completed", "--limit", "4", "--json", "databaseId,attempt,event"]
            stdout = json.dumps([dict(databaseId=i, attempt=2, event="schedule") for i in range(1, 6)])
        else:
            assert args[2] == "view" and args[4:-2] == ["--attempt", "2", "--log"]
            if args[3] == "4":
                raise subprocess.TimeoutExpired(args, timeout=30, output="PRIVATE")
            stdout = {"1": marker(run_attempt="2"), "2": marker("2"),
                      "3": marker("3", run_attempt="2", event="push")}[args[3]]
        return subprocess.CompletedProcess(args, 0, stdout)

    monkeypatch.setattr(qa.subprocess, "run", fake)
    qa.main(["--recent", "4", "--gh", gh])
    out = json.loads(capsys.readouterr().out)
    assert len(calls) == 5 and not cache[0].exists()
    assert out["checked"] == 1 and out["invalid_markers"] == 2
    assert out["missing_logs"] == out["by_event"]["schedule"]["missing_logs"] == 3


@pytest.mark.parametrize("args", [["--recent", "51"], ["--recent", "0"], ["--recent", "1", "path"]])
def test_recent_guardrails(args, monkeypatch):
    monkeypatch.setattr(qa.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected command"))
    with pytest.raises(SystemExit, match="2"):
        qa.main(args)


def test_list_error_is_not_empty_success(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise OSError("PRIVATE")

    monkeypatch.setattr(qa.subprocess, "run", fail)
    with pytest.raises(SystemExit, match="1"):
        qa.main(["--recent", "1"])
    assert "PRIVATE" not in capsys.readouterr().err
