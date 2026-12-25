"""Private handoffs use synthetic receipts, mock sensors and isolated temporary directories."""
from contextlib import closing
from hashlib import sha256
import json
import shutil
import sqlite3

import pandas as pd
import pytest
from requests import ReadTimeout

from src.ingestion.vintages import record
from src.models.demand_v2 import ZONE
from src.runtime.state import WriterBusy, writer
from src.v6 import gap_shadow, grid_signal, handoff, trial


DUE = pd.Timestamp("2026-12-24T10:30Z")
BASE = {"plan.json", "activity.jsonl", "pilot.sqlite3"}
SIDES = {gap_shadow.FILE, grid_signal.FILE}
REJECT = (ValueError, FileNotFoundError, FileExistsError)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def build(tmp_path, monkeypatch):
    def sensor(clock):
        stamp = clock().isoformat()
        return dict(observed_utc=stamp, received_utc=stamp, source_sha256="fixture",
                    gz1_mean_mw=200., gz1_delta_mw=5., gz2_mean_mw=800., gz2_delta_mw=-8.)

    monkeypatch.setattr(grid_signal.transpower, "bounded_fetch", sensor)

    def create(name="source", due=DUE, sides=False):
        root = tmp_path/name
        root.mkdir()
        plan = trial.initialise(root, due-trial.SLOT)
        now = due-2*trial.MARGIN
        monkeypatch.setattr(trial.service, "now", lambda: now)
        trial.emit(root, "started", **plan.fields())
        with closing(trial.service.open_pilot(root/"pilot.sqlite3")) as db:
            if sides:
                grid_signal.configure(root, plan, True, trial.service.now)
                now = due-trial.MARGIN

                def ingest(conn, **kwargs):
                    idx = pd.date_range(end=due-18*trial.SLOT, periods=1345, freq=trial.SLOT)
                    return record(conn, pd.Series(1500., index=idx), now, b"emi", "test")

                monkeypatch.setattr(trial.collector, "ingest", ingest)
                monkeypatch.setattr(trial, "windows", lambda *args: iter([due]))
                trial.collect(root, db, plan, probe=False)
                assert all((root/file).is_file() for file in SIDES)
        (root/"STOP").touch()
        trial.emit(root, "stopped")
        return root

    return create


@pytest.mark.parametrize("sides", [False, True])
def test_round_trip_is_paused_and_bound_to_original_plan(build, tmp_path, sides):
    source, dest = build(sides=sides), tmp_path/"handoff #1"
    expected = BASE | SIDES if sides else BASE
    original = {file: digest(source/file) for file in expected}
    pin = handoff.export(source, dest)
    assert pin == digest(dest/"manifest.json")
    info = handoff.verify(dest, pin)
    assert info["format"] and info["plan_sha256"] == original["plan.json"]
    assert info["files"] == {file: digest(dest/file) for file in expected}
    assert (source/"STOP").is_file() and (dest/"STOP").is_file()
    assert {file: digest(source/file) for file in expected} == original
    assert (source/"activity.jsonl").read_bytes() == (dest/"activity.jsonl").read_bytes()
    plan = trial.load_plan(source)
    assert plan == trial.load_plan(dest)
    with closing(trial.service.read_pilot(dest/"pilot.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == int(sides)
        if sides:
            assert gap_shadow.status(dest, db, plan, DUE)["total"] == 1
            assert grid_signal.status(dest, db, plan, DUE)["matched"] == 1
    assert handoff.verify(dest, pin) == info


@pytest.mark.parametrize("change", ["issue", "finished", "p50", "version", "input", "missing"])
def test_handoff_rejects_divergent_grid_and_gap_ledgers(build, tmp_path, change):
    source = build(sides=True)
    if change == "missing":
        with closing(sqlite3.connect(source/gap_shadow.FILE)) as db:
            db.execute("DROP TRIGGER no_delete")
            db.execute("DELETE FROM estimates")
            db.commit()
    else:
        with closing(sqlite3.connect(source/grid_signal.FILE)) as db:
            db.execute("DROP TRIGGER stop_signals_UPDATE")
            item = json.loads(db.execute("SELECT payload FROM signals").fetchone()[0])
            item.update({"issue": {"issue_utc": (DUE+trial.SLOT).isoformat()},
                         "finished": {"finished_utc": (DUE-pd.Timedelta(minutes=1)).isoformat()},
                         "p50": {"p50": item["p50"]+1.},
                         "version": {"version": "different"},
                         "input": {"input_sha256": "different"}}[change])
            db.execute("UPDATE signals SET payload=?", (json.dumps(item),))
            db.commit()
    dest = tmp_path/"bad-copy"
    with pytest.raises(ValueError, match="invalid_grid_record_time|long_gap_match"):
        handoff.export(source, dest)
    assert not dest.exists()


@pytest.fixture
def outage(build):
    root = build()
    (root/"STOP").unlink()
    plan = trial.load_plan(root)
    with closing(trial.service.open_pilot(root/"pilot.sqlite3")) as db:
        grid_signal.configure(root, plan, True, lambda: DUE-trial.SLOT)
        received = DUE-trial.SLOT
        day = received.tz_convert(ZONE).normalize()
        start = day-pd.DateOffset(days=trial.collector.FULL_DAYS)
        url = (f"{trial.collector.URL}?DateFrom={start:%Y%m%d}&DateTo={day:%Y%m%d}"
               "&RegionType=ZONE&TimeScale=TP&Show=Gwh")
        index = pd.date_range(start.tz_convert("UTC"), DUE-20*trial.SLOT, freq=trial.SLOT)
        record(db, pd.Series(1450., index=index), received, b"first", url)

        def fail(conn):
            raise ReadTimeout("synthetic")

        with pytest.raises(ReadTimeout):
            trial.service.observe(db, fail, lambda: DUE-trial.MARGIN, expected_issue=DUE)
        state = grid_signal.capture(root, db, plan, DUE, lambda: DUE-pd.Timedelta(minutes=2))
        assert state == "unmatched"
        trial.emit(root, "grid_signal", due_utc=DUE.isoformat(), state=state)
        # A later revision must not enter the historical validation.
        record(db, pd.Series([2000.], index=index[-1:]), DUE+trial.SLOT, b"late", url)
        assert grid_signal.status(root, db, plan, DUE)["outage_6h"]["warming_up"] == 1
    (root/"STOP").touch()
    return root


def test_outage_round_trip_ignores_later_revisions(outage, tmp_path):
    dest = tmp_path/"copy"
    pin = handoff.export(outage, dest)
    assert handoff.verify(dest, pin)["files"].keys() == BASE | {grid_signal.FILE}
    with closing(trial.service.read_pilot(dest/"pilot.sqlite3")) as db:
        assert not db.execute("SELECT 1 FROM outlook").fetchone()
        report = grid_signal.status(dest, db, trial.load_plan(dest), DUE)
        assert report["matched"] == 0 and report["outage_6h"]["warming_up"] == 1


def test_outage_fit_and_corrections_are_verified_not_merely_copied(outage, monkeypatch):
    def fitted(db, prior, item, cutoff):
        item["nowcast"].update(state="predicted", fit_sha256="test_fit", train_n=98,
                               train_days=7, control_mw=1420., augmented_mw=1480.)

    monkeypatch.setattr(handoff.now_live, "_fit", fitted)
    plan = trial.load_plan(outage)
    with closing(trial.service.read_pilot(outage/grid_signal.FILE)) as side:
        row, = grid_signal._history(side, plan.last)
    with closing(trial.service.read_pilot(outage/"pilot.sqlite3")) as db:
        row["nowcast"] = handoff.now_live.estimate(db, [], row)
        row["outage_6h"] = handoff.outage_sensor.estimate(db, plan, row)
        handoff._check_outages(db, plan, [row])
        row["outage_6h"]["augmented_mw"] += 2
        with pytest.raises(ValueError, match="outage"):
            handoff._check_outages(db, plan, [row])


def test_withheld_outage_and_unwritten_missed_grid_do_not_require_points(outage, tmp_path):
    with closing(sqlite3.connect(outage/grid_signal.FILE)) as side:
        side.execute("DROP TRIGGER stop_signals_UPDATE")
        item = json.loads(side.execute("SELECT payload FROM signals").fetchone()[0])
        item["outage_6h"] = dict(state="withheld", reason="ValueError")
        side.execute("UPDATE signals SET payload=?", (json.dumps(item),))
        side.commit()
    trial.emit(outage, "grid_signal", due_utc=(DUE+trial.SLOT).isoformat(), state="missed")
    assert handoff.export(outage, tmp_path/"copy")


@pytest.mark.parametrize("change", ["receipt", "plan", "shared_digest", "baseline", "closing",
                                    "target", "observed", "withheld_points", "late", "missing"])
def test_changed_grid_rows_cannot_hide_in_trusted_snapshot(outage, tmp_path, change):
    with closing(sqlite3.connect(outage/grid_signal.FILE)) as side:
        side.execute("DROP TRIGGER stop_signals_UPDATE")
        item = json.loads(side.execute("SELECT payload FROM signals").fetchone()[0])
        base, current = item["outage_6h"], item["nowcast"]
        if change == "receipt":
            base["receipt_utc"] = (DUE-2*trial.SLOT).isoformat()
        elif change == "plan":
            base["plan_sha256"] = "different"
        elif change == "shared_digest":
            base["input_sha256"] = current["input_sha256"] = "same_wrong_digest"
        elif change == "baseline":
            base["p50"] += 1
        elif change == "closing":
            current["prior_mw"] += 1
        elif change == "target":
            base["target_start_utc"] = DUE.isoformat()
        elif change == "observed":
            item["observed_utc"] = (DUE-trial.SLOT).isoformat()
        elif change == "withheld_points":
            base.update(state="withheld", reason="bad_sensor")
        elif change == "late":
            side.execute("PRAGMA ignore_check_constraints=ON")
            late = trial.load_plan(outage).last+trial.SLOT
            side.execute("UPDATE signals SET finished=?", (late.value,))
        elif change == "missing":
            side.execute("DROP TRIGGER stop_signals_DELETE")
            side.execute("DELETE FROM signals")
        side.execute("UPDATE signals SET payload=?", (json.dumps(item),))
        side.commit()
    dest = tmp_path/"invalid"
    with pytest.raises(ValueError, match="outage|grid|Damaged sidecar"):
        handoff.export(outage, dest)
    assert not dest.exists()


def test_wrong_primary_ledger_fails_even_with_a_fresh_manifest(outage, build, tmp_path):
    dest = tmp_path/"copy"
    handoff.export(outage, dest)
    # An earlier copy of the same plan does not contain the original EMI failure.
    prior = build("prior")
    shutil.copyfile(prior/"pilot.sqlite3", dest/"pilot.sqlite3")
    manifest = dest/"manifest.json"
    manifest.write_text(json.dumps(handoff._describe(dest)), encoding="utf8")
    with pytest.raises(ValueError, match="outage"):
        handoff.verify(dest, digest(manifest))
    assert (dest/"STOP").exists()


def test_committed_wal_pages_travel_without_live_journals(build, tmp_path):
    source, dest = build(), tmp_path/"copy"
    with closing(trial.service.open_pilot(source/"pilot.sqlite3")) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("PRAGMA wal_autocheckpoint=0")
        with db:
            db.execute("INSERT INTO attempts(issue,finished,state,reason) VALUES(?,?,'failed','fixture')",
                       (DUE.value, (DUE-trial.MARGIN).value))
        assert (source/"pilot.sqlite3-wal").stat().st_size > 0
        pin = handoff.export(source, dest)
    handoff.verify(dest, pin)
    with closing(trial.service.read_pilot(dest/"pilot.sqlite3")) as db:
        assert db.execute("SELECT issue,reason FROM attempts").fetchall() == [(DUE.value, "fixture")]


@pytest.mark.parametrize("busy", ["pilot.sqlite3", "watchdog.sqlite3"])
def test_busy_guard_refuses_even_if_stop_exists(build, tmp_path, busy):
    source, dest = build(), tmp_path/"copy"
    with writer(source/busy), pytest.raises(WriterBusy):
        handoff.export(source, dest)
    assert not dest.exists()
    assert handoff.export(source, dest)


@pytest.mark.parametrize("member", sorted(BASE | {"STOP"}))
def test_source_incomplete_or_not_paused(build, tmp_path, member):
    source, dest = build(), tmp_path/"copy"
    (source/member).unlink()
    with pytest.raises(REJECT):
        handoff.export(source, dest)
    assert not dest.exists() and not (source/member).exists()


def test_destination_must_be_new(build, tmp_path):
    source, dest = build(), tmp_path/"copy"
    dest.mkdir()
    (dest/"important").write_text("retain", encoding="utf8")
    with pytest.raises(FileExistsError):
        handoff.export(source, dest)
    assert list(dest.iterdir()) == [dest/"important"]
    assert (dest/"important").read_text(encoding="utf8") == "retain"


@pytest.mark.parametrize("file", sorted(SIDES))
def test_foreign_trial_sidecar_cannot_be_merged(build, tmp_path, file):
    source = build()
    # Its rows lie inside the source calendar, but belong to a different trial.
    foreign = build("different", DUE+trial.SLOT, sides=True)
    shutil.copyfile(foreign/file, source/file)
    with pytest.raises(ValueError):
        handoff.export(source, tmp_path/"copy")
    assert not (tmp_path/"copy").exists()


@pytest.mark.parametrize("file,event", [(gap_shadow.FILE, "long_gap_shadow"),
                                         (grid_signal.FILE, "grid_signal")])
def test_logged_sidecar_must_not_silently_disappear(build, tmp_path, file, event):
    source = build(sides=True)
    entries = [json.loads(line) for line in (source/"activity.jsonl").read_bytes().splitlines()]
    assert any(row["event"] == event and row["state"] in ("recorded", "warming_up")
               for row in entries)
    (source/file).unlink()
    with pytest.raises(ValueError):
        handoff.export(source, tmp_path/"copy")
    assert not (tmp_path/"copy").exists()


def test_started_event_must_match_source_calendar(build, tmp_path):
    source = build()
    plan = trial.load_plan(source)
    earlier = trial.Plan(plan.first-trial.SLOT, plan.version, plan.point_version)
    log = source/"activity.jsonl"
    first = dict(at_utc=(earlier.first-trial.MARGIN).isoformat(), event="started", **earlier.fields())
    log.write_bytes(json.dumps(first).encode()+b"\n"+log.read_bytes())
    with pytest.raises(ValueError):
        handoff.export(source, tmp_path/"copy")
    assert not (tmp_path/"copy").exists()


def test_valid_manifest_does_not_override_model_mismatch(build, tmp_path, monkeypatch):
    source, dest = build(), tmp_path/"copy"
    pin = handoff.export(source, dest)
    monkeypatch.setattr(trial, "weight_version", lambda: "different-version")
    with pytest.raises(ValueError):
        handoff.verify(dest, pin)
    assert (dest/"STOP").is_file()


def test_bad_plan_cannot_be_exported(build, tmp_path):
    source = build()
    plan = trial.load_plan(source).fields()
    plan["planned"] += 1
    (source/"plan.json").write_text(json.dumps(plan), encoding="utf8")
    with pytest.raises(ValueError):
        handoff.export(source, tmp_path/"copy")
    assert not (tmp_path/"copy").exists()


def test_independent_pin_detects_manifest_replacement(build, tmp_path):
    source, dest = build(), tmp_path/"copy"
    pin = handoff.export(source, dest)
    wrong = ("0" if pin[0] != "0" else "1")+pin[1:]
    with pytest.raises(ValueError):
        handoff.verify(dest, wrong)
    log = dest/"activity.jsonl"
    log.write_bytes(log.read_bytes()+b"{}\n")
    manifest = dest/"manifest.json"
    replacement = json.loads(manifest.read_bytes())
    replacement["files"][log.name] = digest(log)
    manifest.write_text(json.dumps(replacement), encoding="utf8")
    with pytest.raises(ValueError):
        handoff.verify(dest, pin)


@pytest.mark.parametrize("file", sorted(BASE | SIDES))
def test_file_changed_after_export(build, tmp_path, file):
    source, dest = build(sides=file in SIDES), tmp_path/"copy"
    pin = handoff.export(source, dest)
    with (dest/file).open("ab") as target:
        target.write(b" ")
    with pytest.raises(ValueError):
        handoff.verify(dest, pin)


@pytest.mark.parametrize("file", ["STOP", "activity.jsonl", "pilot.sqlite3"])
def test_missing_destination_member_is_never_repaired(build, tmp_path, file):
    source, dest = build(), tmp_path/"copy"
    pin = handoff.export(source, dest)
    (dest/file).unlink()
    with pytest.raises(REJECT):
        handoff.verify(dest, pin)
    assert not (dest/file).exists()


@pytest.mark.parametrize("extra", ["pilot.sqlite3-wal", "pilot.sqlite3-shm",
                                   "pilot.sqlite3-journal", grid_signal.FILE, gap_shadow.FILE])
def test_stale_database_members_rejected_before_opening(build, tmp_path, extra):
    source, dest = build(), tmp_path/"copy"
    pin = handoff.export(source, dest)
    (dest/extra).write_bytes(b"untrusted")
    with pytest.raises(REJECT):
        handoff.verify(dest, pin)
    assert (dest/extra).read_bytes() == b"untrusted"


def test_symlink_to_identical_bytes_is_not_an_independent_copy(build, tmp_path):
    source, dest = build(), tmp_path/"copy"
    pin = handoff.export(source, dest)
    log = dest/"activity.jsonl"
    log.unlink()
    try:
        log.symlink_to(source/log.name)
    except (OSError, NotImplementedError):
        pytest.skip("Filesystem does not permit symbolic links")
    with pytest.raises(REJECT):
        handoff.verify(dest, pin)
