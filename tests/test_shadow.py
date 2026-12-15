"""Only synthetic clocks, in-memory predictions and isolated SQLite ledgers."""
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import operations, shadow
from src.ingestion import vintages
from src.models.demand_v2 import HORIZON_STEPS, SLOT
from src.models.registry import HISTORY

ISSUE = pd.Timestamp("2026-09-26T14:00:00Z")  # NZ spring DST jump; UTC grid is unchanged.
CUTOFF = ISSUE - pd.Timedelta(minutes=2)
SECOND = pd.Timedelta(seconds=1)


def serving(_bundle, loads, *, delayed):
    issue = loads.index[-1] + SLOT
    assert delayed
    return [dict(horizon_hours=h / 2, target_start_utc=(issue + h * SLOT).isoformat(),
                 baseline_mw=1800., tree_mw=1820., blend_mw=1844.) for h in HORIZON_STEPS]


def candidate(_bundle, loads):
    issue = loads.index[-1] + SLOT
    return [dict(horizon_hours=h / 2, target_start_utc=(issue + h * SLOT).isoformat(),
                 p05=1810., p10=1820., p25=1830., p50=1840., p75=1850., p90=1860., p95=1870.,
                 risk=.8) for h in HORIZON_STEPS]


def times(*stamps):
    return iter(stamps).__next__


@pytest.fixture
def db(tmp_path, monkeypatch):
    connection = vintages.connect(tmp_path / "ledger.sqlite3")
    grid = pd.date_range(end=ISSUE - 3 * SLOT, periods=HISTORY - 2, freq=SLOT)
    vintages.record(connection, pd.Series(1777., grid), CUTOFF, b"history", "fixture")
    monkeypatch.setattr(operations, "predict", serving)
    monkeypatch.setattr(shadow, "_load", lambda: ("candidate-a", {}))
    monkeypatch.setattr(shadow, "_predict", candidate)
    yield connection
    connection.close()


def issue(db, finish=ISSUE):
    return operations.issue_next(db, "serving-a", {}, times(CUTOFF, CUTOFF + SECOND, finish),
                                 shadow=True)


def test_same_delayed_history_immutable_retry_and_replay(db, monkeypatch):
    inputs = []

    def save_served(bundle, loads, *, delayed):
        inputs.append(loads.copy())
        loads.iloc[-4] = 0.  # Mutating caller must not affect the other model's request.
        return serving(bundle, loads, delayed=delayed)

    def save_proposal(bundle, loads):
        assert len(operations.forecasts(db, CUTOFF + SECOND)) == 4
        inputs.append(loads.copy())
        return candidate(bundle, loads)

    monkeypatch.setattr(operations, "predict", save_served)
    monkeypatch.setattr(shadow, "_predict", save_proposal)
    run = issue(db)
    assert run["inserted"] and run["shadow"]["status"] == "ok"
    assert len(inputs) == 2 and inputs[0].equals(inputs[1])
    assert len(inputs[0]) == HISTORY and inputs[0].isna().sum() == 2
    assert inputs[0].iloc[-2:].isna().all()
    assert run["shadow"]["input_sha256"] == shadow.input_digest(inputs[0], CUTOFF)
    assert shadow.input_digest(inputs[0], CUTOFF + SECOND) != run["shadow"]["input_sha256"]
    with pytest.raises(ValueError, match="No visible"):
        shadow.replay_input(db, ISSUE, CUTOFF)
    assert not issue(db)["inserted"] and len(inputs) == 3
    assert db.execute("SELECT count(*) FROM shadow_runs").fetchone() == (1,)
    assert operations.forecasts(db, ISSUE).served_mw.eq(1800.).all()
    # A later revision cannot change the exact history used for either issuance.
    vintages.record(db, pd.Series([10.], [ISSUE - 3 * SLOT]), ISSUE + SECOND, b"new", "fixture")
    assert shadow.replay_input(db, ISSUE, ISSUE + SECOND).equals(inputs[0])
    assert shadow.shadow_report(db, ISSUE - SECOND, 1)["served"] == 0
    report = shadow.shadow_report(db, ISSUE, 1)
    assert report["scheduled"] == 48 and report["missed"] == 47
    assert report["requested"] == report["proposed"] == report["served"] == 1
    assert report["status"] == "awaiting_labels"
    assert all(g["n"] == 0 and g["pending"] == 1 for g in report["groups"])
    for sql in ("UPDATE shadow_runs SET version='b'", "DELETE FROM shadow_runs",
                "INSERT OR REPLACE INTO shadow_runs SELECT * FROM shadow_runs"):
        with pytest.raises(sqlite3.IntegrityError, match="Append only"):
            db.execute(sql)


def test_d7_labels_include_cutoff_not_later_revisions_or_withdrawals(db):
    issue(db)
    targets = [ISSUE + h * SLOT for h in HORIZON_STEPS]
    deadline = targets[0] + SLOT + pd.Timedelta(days=7)
    vintages.record(db, pd.Series([1700., 1900.], targets[:2]), deadline - SECOND, b"a", "fixture")
    vintages.record(db, pd.Series([1845., None], targets[:2]), deadline, b"b", "fixture")
    vintages.record(db, pd.Series([1600., 1800.], targets[:2]), deadline + SLOT + SECOND,
                    b"c", "fixture")
    before = shadow.shadow_report(db, deadline - SECOND, 9)
    assert all(g["n"] == 0 and g["pending"] == 1 for g in before["groups"])
    at_cutoff = shadow.shadow_report(db, deadline, 9)
    assert at_cutoff["status"] == "scored" and at_cutoff["groups"][0]["n"] == 1
    assert at_cutoff["groups"][1]["pending"] == 1
    report = shadow.shadow_report(db, deadline + pd.Timedelta(days=2), 10)
    json.dumps(report, allow_nan=False)
    assert report["horizons"][0]["scheduled"] == 480
    assert report["horizons"][0]["available_labels"] > report["horizons"][0]["paired"] == 1
    assert report["horizons"][0]["paired_fraction"] < .01
    first, *withdrawn_or_missing = report["groups"]
    assert first["policy"] == "seasonal_fallback" and first["delay_minutes"] == 60
    assert first["served_mae_mw"] == 45 and first["candidate_mae_mw"] == 5
    assert first["delta_mae_mw"] == -40 and first["wis_mw"] == pytest.approx(14.5 / 3.5)
    assert first["high_n"] == 1 and first["brier"] == pytest.approx(.04)
    assert first["coverage_90"] == 1 and first["width_90_mw"] == 60
    assert all(g["n"] == 0 and g["missing_labels"] == 1 for g in withdrawn_or_missing)


@pytest.mark.parametrize("change", [
    {"risk": 1.1}, {"p90": 1890.}, {"p50": float("nan")}, {"horizon_hours": 1.},
    {"target_start_utc": ISSUE.isoformat()}, {"p10": -1.},
])
def test_bad_candidate_never_reaches_serving_or_paired_metrics(db, monkeypatch, change):
    def invalid(bundle, loads):
        rows = candidate(bundle, loads)
        rows[0].update(change)
        return rows

    monkeypatch.setattr(shadow, "_predict", invalid)
    assert issue(db)["shadow"]["failure"] == "validate:ValueError"
    assert db.execute("SELECT predictions FROM shadow_runs").fetchone() == (None,)
    report = shadow.shadow_report(db, ISSUE)
    assert report["status"] == "no_proposals" and report["groups"] == []
    assert report["failed"] == report["served"] == 1
    assert operations.forecasts(db, ISSUE).served_mw.eq(1800.).all()


def test_late_candidate_and_clock_visibility(db):
    assert issue(db, ISSUE + SECOND)["shadow"]["status"] == "late"
    assert shadow.shadow_report(db, ISSUE)["unresolved"] == 1
    later = shadow.shadow_report(db, ISSUE + SECOND)
    assert later["late"] == 1 and later["proposed"] == later["unresolved"] == 0
    assert db.execute("SELECT predictions FROM shadow_runs").fetchone() == (None,)


def test_poll_deadline_and_retry_are_unambiguous(db, monkeypatch):
    def registry():
        return "serving-a", {}, {}

    def offline(_db):
        raise TimeoutError("omit sensitive diagnostic")

    monkeypatch.setattr(vintages, "poll", offline)
    with pytest.raises(TimeoutError):
        vintages.collect_once(db, registry, shadow=True, clock=times(CUTOFF, CUTOFF + SECOND))
    monkeypatch.setattr(vintages, "poll", lambda _: {})
    with pytest.raises(ValueError, match="Missed boundary"):
        vintages.collect_once(db, registry, shadow=True,
                              clock=times(CUTOFF, ISSUE + SECOND, ISSUE + SECOND))
    assert shadow.shadow_report(db, ISSUE, 1)["failure_counts"] == {"poll:TimeoutError": 1}
    report = shadow.shadow_report(db, ISSUE + SECOND, 1)
    assert report["missed"] == report["scheduled"] == 48 and report["served"] == 0
    assert report["failure_counts"] == {"poll:TimeoutError": 1, "late_issue:ValueError": 1}
    assert "sensitive" not in json.dumps(report)
    with pytest.raises(ValueError, match="requires issuance"):
        vintages.collect_once(db, shadow=True)


def test_collector_load_failure_and_v1_only_no_dependency(db, monkeypatch):
    def no_model():
        raise ImportError("no optional runtime")

    def registry():
        return "serving-a", {}, {}

    monkeypatch.setattr(shadow, "_load", no_model)
    monkeypatch.setattr(vintages, "poll", lambda _: {})
    result = vintages.collect_once(db, registry, shadow=True, clock=lambda: CUTOFF)
    assert result["forecast"]["inserted"]
    assert result["forecast"]["shadow"]["failure"] == "load:ImportError"
    second = vintages.collect_once(db, registry, clock=lambda: ISSUE + SLOT)
    assert second["forecast"]["inserted"] and "shadow" not in second["forecast"]
    report = shadow.shadow_report(db, ISSUE + SLOT)
    assert report["served"] == 2 and report["requested"] == report["failed"] == 1
    assert report["failure_counts"] == {"load:ImportError": 1}


def test_concurrent_receipt_invalidates_in_flight_snapshot(db, monkeypatch):
    def revised(bundle, loads, *, delayed):
        vintages.record(db, pd.Series([1900.], [ISSUE - 3 * SLOT]), CUTOFF + SECOND,
                        b"correction", "fixture")
        return serving(bundle, loads, delayed=delayed)

    monkeypatch.setattr(operations, "predict", revised)
    with pytest.raises(ValueError, match="vintage changed"):
        operations.issue_next(db, "a", {}, lambda: ISSUE, shadow=True)
    assert operations.forecasts(db, ISSUE).empty
    assert shadow.shadow_report(db, ISSUE)["requested"] == 0


def test_separate_versions_delay_buckets_and_no_retroactive_shadow(db, monkeypatch):
    def registry():
        return "serving-a", {}, {}

    monkeypatch.setattr(vintages, "poll", lambda _: {})
    assert vintages.collect_once(db, registry, clock=lambda: CUTOFF)["forecast"]["inserted"]
    assert not issue(db)["inserted"]
    for i, key in enumerate(("a", "b", "b"), start=1):
        monkeypatch.setattr(shadow, "_load", lambda: (key, {}))
        t = CUTOFF + i * SLOT
        if i == 2:
            # Newest visible slot now ends at ISSUE - 30 min; hold delay at 90 min.
            vintages.record(db, pd.Series([1900.], [ISSUE - 2 * SLOT]), t, b"new", "fixture")
        vintages.collect_once(db, registry, shadow=True, clock=lambda: t)
    report = shadow.shadow_report(db, ISSUE + 3 * SLOT, days=1)
    assert report["served"] == 4 and report["requested"] == report["proposed"] == 3
    assert len(report["groups"]) == 12
    assert {(g["candidate_version"], g["delay_minutes"]) for g in report["groups"]} == {
        ("a", 90), ("b", 90), ("b", 120)}
    for invalid in (0, 367, True, 1.5):
        with pytest.raises(ValueError, match="days"):
            shadow.shadow_report(db, ISSUE, invalid)


def test_real_v4_feature_and_prediction_contract_with_fixture_estimators(tmp_path, monkeypatch):
    from src.v4 import model, release

    def raw(bundle, x):
        assert x.delay.tolist() == [2] * 4 and x.lead.tolist() == list(HORIZON_STEPS)
        return x.ramp.to_numpy()[:, None] + np.arange(-3, 4), np.zeros(len(x))

    fixture = {"offset": dict.fromkeys(HORIZON_STEPS, 2.),
               "platt": SimpleNamespace(predict_proba=lambda x: np.tile([.75, .25], (len(x), 1)))}
    monkeypatch.setattr(operations, "predict", serving)
    monkeypatch.setattr(release, "load_candidate", lambda: ("fixture", fixture))
    monkeypatch.setattr(model, "raw", raw)
    with closing(vintages.connect(tmp_path / "contract.sqlite3")) as db:
        grid = pd.date_range(end=ISSUE - 3 * SLOT, periods=HISTORY - 2, freq=SLOT)
        vintages.record(db, pd.Series(1777., grid), CUTOFF, b"history", "fixture")
        assert issue(db)["shadow"]["status"] == "ok"
        rows = json.loads(db.execute("SELECT predictions FROM shadow_runs").fetchone()[0])
        assert all((r["p05"], r["p50"], r["p95"], r["risk"]) == (1772, 1777, 1782, .25)
                   for r in rows)
