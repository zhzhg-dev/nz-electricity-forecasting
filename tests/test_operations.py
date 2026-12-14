import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import operations
from src.config import PATHS
from src.ingestion.vintages import connect, as_of, record
from src.models import registry
from src.models.demand_v2 import boundary, SLOT
from src.models.monitor import live, screen, winter


@pytest.fixture
def db(tmp_path):
    handle = connect(tmp_path / "sample.sqlite3")
    yield handle
    handle.close()


def test_receipts_revisions_withdrawals_and_future_slot(db):
    stamp = boundary("2026-07-01")
    data = pd.Series([101., 102., 103.], index=pd.date_range(stamp, periods=3, freq=SLOT))
    first = stamp + SLOT
    assert record(db, data, first, b"a", "test")["changed"] == 1
    assert as_of(db, stamp).empty
    assert record(db, data, first + pd.Timedelta(seconds=1), b"a", "test")["changed"] == 0
    data.iloc[0] = 99
    assert record(db, data, first + SLOT, b"b", "test")["revised"] == 1
    data.iloc[0] = np.nan
    record(db, data, first + 2 * SLOT, b"c", "test")
    assert list(as_of(db, first)) == [101.]
    assert list(as_of(db, first + SLOT)) == [99., 102.]
    assert pd.isna(as_of(db, first + 2 * SLOT).iloc[0])
    with pytest.raises(ValueError, match="chronological"):
        record(db, data, first + SLOT, b"d", "test")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE events SET mw=0")
    assert db.execute("SELECT count(*) FROM bodies").fetchone()[0] == 3


def dummy(issue):
    return [dict(horizon_hours=h / 2, target_start_utc=(issue + h * SLOT).isoformat(),
                 baseline_mw=100., tree_mw=101., blend_mw=102.) for h in (1, 2, 12, 48)]


def test_delayed_issue_is_not_backfilled_or_reported_as_live_blend(db, monkeypatch):
    issue = boundary("2027-06-01")
    now = issue - pd.Timedelta(minutes=2)
    data = pd.Series(100., index=pd.date_range(end=issue - 3 * SLOT, periods=1343, freq=SLOT))
    record(db, data, now, b"1", "test")
    monkeypatch.setattr(operations, "predict", lambda *a, **kw: dummy(issue))
    first = operations.issue_next(db, "key", {}, lambda: now)
    assert first["inserted"] and first["missing_inputs"] == 2
    assert not operations.issue_next(db, "other", {}, lambda: now)["inserted"]
    assert operations.forecasts(db, now - SLOT).empty
    output = live(db, issue)
    assert output["latest"][0]["served_mw"] == 100.
    assert output["latest"][0]["policy"] == "seasonal_fallback"
    assert output["groups"][0]["status"] == "insufficient"
    times = iter([now, issue + SLOT])
    with pytest.raises(ValueError, match="backfill"):
        operations.issue_next(db, "key", {}, lambda: next(times))
    with pytest.raises(ValueError, match="not complete"):
        operations.score_winter(db, now)
    with pytest.raises(ValueError, match="Missing"):
        operations.score_winter(db, boundary("2027-09-02"))


def test_prospective_scoring_needs_every_target_including_may_issues(db):
    start, stop = boundary("2027-06-01"), boundary("2027-09-01")
    grid = pd.date_range(start, stop, freq=SLOT, inclusive="left")
    with db:
        for t in pd.date_range(start - 48 * SLOT, stop - 2 * SLOT, freq=SLOT):
            rows = dummy(t)
            for row in rows:
                row.update(input_cutoff_utc=t.isoformat(), policy="blend", served_mw=102.)
            db.execute("INSERT INTO issued_v1 VALUES (?,?,?,?,?)",
                       (t.value, t.value, t.value, "key", json.dumps(rows)))
    record(db, pd.Series(102., index=grid), stop, b"winter", "test")
    scores = operations.score_winter(db, stop)
    assert scores.n.tolist() == [4416] * 4
    assert scores.served_mae.eq(0).all() and scores.baseline_mae.eq(2.).all()


def test_registry_verification_and_rollback(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("r")  # Keep full SHA paths below Windows MAX_PATH.
    first = registry.publish({"weights": {1: .9}}, tmp_path)
    second = registry.publish({"weights": {1: .8}}, tmp_path)
    assert first != second and registry.load(tmp_path)[0] == second
    registry.activate(first, tmp_path)
    assert registry.load(tmp_path)[0] == first
    (tmp_path / second / "model.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        registry.activate(second, tmp_path)
    with pytest.raises(ValueError, match="ID"):
        registry.activate("../other", tmp_path)
    assert registry.load(tmp_path)[0] == first


def test_winter_and_monitor_saved_results():
    frame = pd.read_csv(PATHS.processed / "forward_predictions.csv.gz",
                        parse_dates=["issue_utc", "target_start_utc", "target_end_utc"])
    results = winter(frame)
    assert results.n.tolist() == [4416] * 4 and results.high_n.eq(799).all()
    saved = pd.read_csv(PATHS.reports / "winter_2026.csv")
    np.testing.assert_allclose(results.blend_mae, saved.blend_mae)
    with pytest.raises(ValueError, match="Winter grid"):
        winter(frame[frame.target_start_utc != boundary("2026-06-01")])
    refs = json.loads((PATHS.reports / "monitor_reference.json").read_text())
    changed = pd.DataFrame({"actual_mw": [2000.] * 336, "blend_mw": [1800.] * 336})
    assert screen(changed, refs["1.0"])["status"] == "load shift + MAE rise"
