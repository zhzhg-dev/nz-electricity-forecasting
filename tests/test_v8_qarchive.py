"""Extension validation, schedule identity and safe CLI defaults."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from src.v8 import qarchive as a, qstudy


def record(payload, init=a.FIRST, status=200):
    body = json.dumps(payload)
    return {"url": a.run_url(init), "status": status, "body": body,
            "sha256": sha256(body.encode()).hexdigest()}


def points():
    t = pd.date_range(a.FIRST, periods=96, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    return [dict(latitude=lat, longitude=lon, utc_offset_seconds=0,
                 hourly_units={"temperature_2m": "°C"},
                 hourly=dict(time=t.copy(), temperature_2m=list(range(96))))
            for lat, lon in a.SITES.values()]


def test_both_sites_required_but_a_hole_is_preserved():
    raw = points()
    raw[0]["hourly"]["temperature_2m"][5] = None
    table = a.decode(record(raw), a.FIRST)
    assert len(table) == 192 and np.isnan(table.temperature_c.iloc[5])
    assert table.init_utc.eq(a.FIRST).all()
    assert table.valid_utc.max() == a.FIRST + pd.Timedelta(hours=95)
    with pytest.raises(ValueError):
        a.decode(record(raw[:1]), a.FIRST)
    raw[1]["hourly"]["time"][1] = raw[1]["hourly"]["time"][0]
    with pytest.raises(ValueError):
        a.decode(record(raw), a.FIRST)


def test_only_an_explicit_unavailable_run_can_be_missing():
    init = a.DAYS[0]
    missing = {"reason": "The requested model run is not available. run: 2024-03-10T00:00Z"}
    assert a.decode(record(missing, init, 400), init) is None
    for entry in (record(missing, init, 403), record(missing, init, 500),
                  record({"reason": "invalid parameter"}, init, 400),
                  record(missing, a.FIRST, 400), {**record(missing, init, 400), "body": "{}"}):
        with pytest.raises(ValueError):
            a.decode(entry, init)
    with pytest.raises(ValueError):
        a.decode(record(missing, a.FIRST, 400), a.FIRST)


def test_offline_never_fetches_or_replaces(tmp_path):
    with pytest.raises(FileNotFoundError):
        a.cached(tmp_path, a.FIRST)
    with pytest.raises(SystemExit):
        a.main(["--cache", str(tmp_path), "--output", str(tmp_path), "--fetch"])
    with pytest.raises(SystemExit):
        qstudy.main(["--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        qstudy.main(["--verify", str(tmp_path), "--ledger"])


def test_extension_is_isolated_and_old_snapshot_intact():
    folder = qstudy.DEFAULT_EXTENSION
    table = a.load(folder)
    log = pd.read_csv(folder/a.INDEX)
    assert len(log) == 570
    assert (log.status.iloc[:4] == 400).all()
    assert (log.status.iloc[4:] == 200).all()
    assert log.rows.sum() == 108672
    assert table.init_utc.nunique() == 992
    assert not table.duplicated(["site", "init_utc", "valid_utc"]).any()
    fresh = table.init_utc < pd.Timestamp("2025-10-01", tz="UTC")
    assert table.loc[fresh, "temperature_c"].notna().all()
    assert table.loc[~fresh, "temperature_c"].isna().sum() == 46
    assert (table.valid_utc >= table.init_utc).all()
