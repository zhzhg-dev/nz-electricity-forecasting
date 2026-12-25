"""Exercise the real closing-model fit and its outage-only, six-hour transfer."""
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from requests import ReadTimeout

from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import collector, service
from src.v6 import gap_shadow, grid_signal, nowcast, trial


START = pd.Timestamp("2026-12-24 00:00", tz=ZONE).tz_convert("UTC")
DAY = pd.Timedelta(days=1)
NS = pd.Timedelta(1, "ns")


def _sensor(clock):
    seen = clock()
    k = int((seen.ceil(SLOT)-START)/SLOT)
    return dict(observed_utc=seen.floor("5min").isoformat(), received_utc=seen.isoformat(),
                source_sha256="synthetic", gz1_mean_mw=160.+k%13, gz1_delta_mw=k%9-4.,
                gz2_mean_mw=1050.+80*np.sin(k*np.pi/24), gz2_delta_mw=k%17-8.)


def _full(db, issue):
    """One synthetic full report, already on hand before the issuance window."""
    seen = issue-SLOT
    day = seen.tz_convert(ZONE).normalize()
    first = day-pd.DateOffset(days=collector.FULL_DAYS)
    url = (f"{collector.URL}?DateFrom={first:%Y%m%d}&DateTo={day:%Y%m%d}"
           "&RegionType=ZONE&TimeScale=TP&Show=Gwh")
    index = pd.date_range(first.tz_convert("UTC"), issue-18*SLOT, inclusive="left", freq=SLOT)
    k = (index-START)/SLOT
    loads = pd.Series(1250.+100*np.sin(k*np.pi/24)+k%17, index=index)
    record(db, loads, seen, seen.isoformat().encode(), url)


def _timeout(conn):
    raise ReadTimeout("synthetic")


def test_outage_transfer_uses_real_warmup_and_frozen_future_label(tmp_path, monkeypatch):
    monkeypatch.setattr(grid_signal.transpower, "bounded_fetch", _sensor)
    plan = trial.Plan(START, "fixture", "fixture")
    with closing(service.open_pilot(tmp_path/"pilot.sqlite3")) as db:
        grid_signal.configure(tmp_path, plan, True, lambda: START-SLOT)
        # A closing estimate does not require a matched direct six-hour forecast.
        # Train on 98 sensor observations in seven local dates, not the probe.
        for day in range(7):
            first = START+day*DAY
            _full(db, first)
            for j in range(14):
                issue = first+j*SLOT
                clock = lambda t=issue: t-pd.Timedelta(minutes=2)
                assert grid_signal.capture(tmp_path, db, plan, issue, clock) == "unmatched"

        _full(db, START+7*DAY)  # supply the last day's labels before their own locks
        due = START+14*DAY
        _full(db, due)
        for minutes in (4, 3, 2):
            clock = lambda m=minutes: due-pd.Timedelta(minutes=m)
            with pytest.raises(ReadTimeout):
                service.observe(db, _timeout, clock, expected_issue=due)

        def capture():
            return grid_signal.capture(tmp_path, db, plan, due, lambda: due-pd.Timedelta(minutes=1))

        assert capture() == "unmatched"
        assert capture() is None  # restarting must not duplicate the signal or prediction
        report = grid_signal.status(tmp_path, db, plan, due)
        assert report["windows"] == 99
        assert report["matched"] == report["evidence"]["common"] == 0
        row = report["latest"]
        assert row["state"] == "unmatched" and "version" not in row and "p50" not in row
        current = row["nowcast"]
        assert (current["state"], current["train_n"], current["train_days"]) == ("predicted", 98, 7)
        outage = row["outage_6h"]
        assert outage["state"] == "predicted"
        assert outage["input_sha256"] == current["input_sha256"]
        assert outage["fit_sha256"] == current["fit_sha256"]
        points = ("p50", "seasonal_mw", "control_mw", "augmented_mw")
        assert np.isfinite([outage[k] for k in points]).all()
        for arm in ("control_mw", "augmented_mw"):
            expected = nowcast.adjust(nowcast.load()[1], current["tail_slots"], current["prior_mw"],
                                      current[arm], outage["p50"])
            assert outage[arm] == pytest.approx(expected)
        assert not db.execute("SELECT 1 FROM outlook").fetchone()
        assert db.execute("SELECT count(*) FROM receipts").fetchone() == (9,)
        assert not (tmp_path/gap_shadow.FILE).exists()
        assert report["outage_6h"]["predicted"] == 1 and report["outage_6h"]["paired"] == 0

        target, lock = due+12*SLOT, due+gap_shadow.LOCK
        for seen, value in ((target+SLOT, 1300.), (lock, 1400.), (lock+NS, 9999.)):
            record(db, pd.Series([value], index=[target]), seen, str(value).encode(), "synthetic")
        db.execute("PRAGMA query_only=ON")

        def score(when):
            return grid_signal.status(tmp_path, db, plan, when)["outage_6h"]

        assert score(lock-NS)["paired"] == 0
        frozen = score(lock)
        assert frozen["paired"] == 1
        group, = frozen["by_version"].values()
        assert group["by_target"]["06"]["paired"] == 1
        for name in points:
            assert group["paired_mae_mw"][name] == pytest.approx(abs(outage[name]-1400.))
        assert score(lock+DAY)["by_version"] == frozen["by_version"]
