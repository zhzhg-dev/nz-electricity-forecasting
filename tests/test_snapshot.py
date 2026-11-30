"""Guard the exact, offline-reproducible source behind the public replay."""
import hashlib
import json

import pandas as pd

from src.config import ROOT


def test_pinned_demand_snapshot_matches_manifest_and_complete_market_grid():
    path = ROOT / "data/snapshots/uni_demand_2023_2025.csv.gz"
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"]
    df = pd.read_csv(path)
    assert list(df) == ["timestamp_utc", "demand_mw"]
    times = pd.DatetimeIndex(pd.to_datetime(df.timestamp_utc, utc=True))
    grid = pd.date_range("2023-01-01", "2026-01-01", inclusive="left",
                         freq="30min", tz="Pacific/Auckland").tz_convert("UTC")
    assert times.equals(grid)
    assert len(df) == manifest["rows"] == 52608
    assert df.demand_mw.isna().sum() == manifest["missing_demand"] == 84


def test_forward_snapshot_is_separate_complete_and_pinned():
    path = ROOT / "data/snapshots/uni_demand_2026_jan_oct.csv.gz"
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"]
    assert len(manifest["sources"]) == 10
    frame = pd.read_csv(path)
    grid = pd.date_range("2026-01-01", "2026-11-01", inclusive="left",
                         freq="30min", tz="Pacific/Auckland").tz_convert("UTC")
    assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp_utc, utc=True)).equals(grid)
    assert len(frame) == manifest["rows"] == 14592
    assert frame.demand_mw.isna().sum() == manifest["missing_demand"] == 0
