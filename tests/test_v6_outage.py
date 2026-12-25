"""A cached preview never repairs an outage, observes a target or issues a forecast."""
from contextlib import closing
from types import SimpleNamespace

import pandas as pd
import pytest

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import collector, service
from src.v6 import now_live, outage, outage_sensor, trial

NOW = pd.Timestamp("2026-12-26 00:15", tz=ZONE).tz_convert("UTC")
BOUNDARY = NOW.floor(SLOT)
PLAN = trial.Plan(BOUNDARY-2*SLOT, "v", "p")


@pytest.fixture
def rig(tmp_path):
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        def make(when, *, gap=20, trusted=True, holes=0):
            day = when.tz_convert(ZONE).normalize()
            start = day-pd.DateOffset(days=32)
            url = (f"{collector.URL}?DateFrom={start:%Y%m%d}&DateTo={day:%Y%m%d}"
                   "&RegionType=ZONE&TimeScale=TP&Show=Gwh")
            index = pd.date_range(start.tz_convert("UTC"), BOUNDARY-gap*SLOT, freq=SLOT)
            loads = pd.Series(1400., index=index)
            loads.iloc[500:500+holes] = float("nan")
            record(db, loads, when, when.isoformat().encode(), url if trusted else "untrusted")

        def note(issue=BOUNDARY, reason="source:ReadTimeout"):
            db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,'failed',?)",
                       (issue.value, (issue-pd.Timedelta(minutes=2)).value, reason))
            db.commit()

        yield SimpleNamespace(db=db, make=make, note=note, root=tmp_path)


def test_uses_cache_only_after_network_failure_and_stops_on_recovery(rig):
    seen = NOW-4*SLOT
    rig.make(seen)
    assert outage.inspect(rig.db, PLAN, NOW)["state"] == "inactive"
    rig.note()
    rig.make(NOW+pd.Timedelta(minutes=1))
    rig.db.execute("PRAGMA query_only=ON")
    result = outage.status(rig.root, rig.db, PLAN, NOW)
    assert result["trial_credit"] == 0 and result["release"] == "hold"
    preview = result["preview"]
    assert preview["state"] == "available"
    assert preview["receipt_utc"] == seen.isoformat()
    assert preview["tail_slots"] == 20
    assert preview["target_start_utc"] == (BOUNDARY+13*SLOT).isoformat()
    assert 0 <= preview["p05"] <= preview["p50"] <= preview["p95"]
    assert outage.inspect(rig.db, PLAN, NOW+pd.Timedelta(minutes=2))["state"] == "recovered"
    assert outage.inspect(rig.db, PLAN, NOW+SLOT)["state"] == "inactive"
    assert not rig.db.execute("SELECT 1 FROM outlook").fetchone()
    assert not (rig.root/"long-gap.sqlite3").exists()


@pytest.mark.parametrize("params", [{"gap": 37}, {"gap": 6}, {"holes": 7}, {"trusted": False}])
def test_no_estimate_outside_supported_inputs(rig, params):
    rig.make(NOW-3*SLOT, **params)
    rig.note()
    result = outage.inspect(rig.db, PLAN, NOW)
    assert result["state"] == "withheld" and "p50" not in result


def test_no_preview_from_expired_history_model_failure_or_old_window(rig):
    rig.make(NOW-26*SLOT, gap=27)
    rig.note()
    assert outage.inspect(rig.db, PLAN, NOW)["reason"] == "no_recent_full_history"
    rig.note(reason="inference:ValueError")
    assert outage.inspect(rig.db, PLAN, NOW)["state"] == "inactive"
    assert outage.inspect(rig.db, PLAN, PLAN.finish)["state"] == "inactive"
    with pytest.raises(ValueError):
        outage.cached(rig.db, BOUNDARY, NOW)


def _signal(db):
    received = BOUNDARY-pd.Timedelta(minutes=1)
    row = dict(issue_utc=BOUNDARY.isoformat(), received_utc=received.isoformat(),
               observed_utc=received.floor("5min").isoformat(), finished_utc=received.isoformat(),
               state="unmatched", gz1_mean_mw=200., gz1_delta_mw=2.,
               gz2_mean_mw=900., gz2_delta_mw=-6.)
    row["nowcast"] = now_live.estimate(db, [], row)
    return row


def test_outage_grid_requires_same_boundary_same_vintage_and_no_recovery(rig):
    rig.make(NOW-4*SLOT)
    rig.note(BOUNDARY-SLOT)
    row = _signal(rig.db)
    assert outage_sensor.estimate(rig.db, PLAN, row) is None
    rig.note()
    row["nowcast"]["input_sha256"] = "different"
    with pytest.raises(ValueError, match="inconsistent_outage_pair"):
        outage_sensor.estimate(rig.db, PLAN, row)
    rig.make(BOUNDARY-pd.Timedelta(seconds=90))
    assert outage_sensor.estimate(rig.db, PLAN, row) is None


def test_shadow_can_freeze_baseline_but_never_score_warmup_as_sensor(rig):
    rig.make(NOW-4*SLOT)
    rig.note()
    row = _signal(rig.db)
    rig.db.execute("PRAGMA query_only=ON")
    row["outage_6h"] = item = outage_sensor.estimate(rig.db, PLAN, row)
    assert item["state"] == "warming_up" and "augmented_mw" not in item
    before = outage_sensor.summarize(rig.db, PLAN, [row], BOUNDARY-pd.Timedelta(seconds=1))
    assert not before["recorded"]
    report = outage_sensor.summarize(rig.db, PLAN, [row], BOUNDARY)
    assert report["recorded"] == report["pending"] == report["warming_up"] == 1
    assert report["predicted"] == report["paired"] == report["trial_credit"] == 0
    mature = outage_sensor.summarize(rig.db, PLAN, [row], BOUNDARY+trial.LOCK)
    assert mature["missing_label"] == 1 and not mature["pending"]
    with pytest.raises(ValueError, match="invalid_outage_record"):
        outage_sensor.summarize(rig.db, PLAN, [row, row], BOUNDARY)
    item["plan_sha256"] = "other"
    with pytest.raises(ValueError, match="changed_outage_history"):
        outage_sensor.summarize(rig.db, PLAN, [row], BOUNDARY)
