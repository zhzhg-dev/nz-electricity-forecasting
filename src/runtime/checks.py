"""Offline release and relocation checks. Never issue to the operator's ledger."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT
from src.models.registry import HISTORY
from src.runtime.audit import audit
from src.runtime.transfer import backup, restore
from src.v5 import service


def _fixture(destination):
    """Produce one deterministic synthetic issue for a fresh checkout or container."""
    issue = pd.Timestamp("2026-08-01T12:00Z")
    cutoff = issue - pd.Timedelta(minutes=5)
    index = pd.date_range(end=issue-2*SLOT, periods=HISTORY-1, freq=SLOT)
    sample = pd.Series(1400., index=index)
    with closing(service.open_pilot(destination)) as db:
        service.observe(db, lambda db: record(db, sample, cutoff, b"fixture", "offline"),
                        lambda: cutoff)
        result = service.latest(db, issue)
    if (not result or result["status"] != "ready" or len(result["forecasts"]) != 49
            or result["point_check"] != "available"):
        raise ValueError("Offline model check failed")
    return {name: result[name] for name in ("version", "point_version")}


def doctor(path):
    """Validate CPU models independently from actual feed/collector availability."""
    with TemporaryDirectory() as tmp:
        models = _fixture(Path(tmp)/"pilot.sqlite3")
    result = dict(models="ok", **models, database=str(path), ledger="not_started",
                  release="hold", network_used=False)
    if path.exists():
        with closing(service.read_pilot(path)) as db:
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("Ledger quick check failed")
            result["ledger"] = service.status(db, service.now(), days=1)["state"]
    return result


def _readback(path, when):
    with closing(service.read_pilot(path)) as db:
        db.execute("BEGIN")
        return service.latest(db, when), service.status(db, when), audit(db, when)


def rehearse(path, *, demo=False):
    """Same UTC reference time at both ends. A live write during comparison may fail it."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if demo:
            path = root/"origin.sqlite3"
            _fixture(path)
            when = pd.Timestamp("2026-08-01T12:00Z")
        else:
            when = service.now()
        archive = root/"move.pilot.zip"
        replica = root/"target"/"pilot.sqlite3"
        before = _readback(path, when)
        manifest = backup(path, archive)
        if restore(archive, replica) != manifest or _readback(replica, when) != before:
            raise ValueError("Transfer changed recorded evidence; check for an active writer")
        return dict(result="matched", source="synthetic" if demo else "local",
                    as_of_utc=when.isoformat(), manifest=manifest,
                    compared=["latest", "readiness", "availability"])
