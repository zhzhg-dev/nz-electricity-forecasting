"""Materialize a verified regional snapshot, or fetch a separate forward evaluation window."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import PATHS, ROOT, load_config
from src.ingestion.emi import download_demand, load_demand


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_snapshot(start: str, end: str, output: Path, existing: Path | None = None):
    config = load_config()
    start_day, end_day = pd.Timestamp(start), pd.Timestamp(end)
    if start_day > end_day:
        raise ValueError("Start date exceeds end date")
    tz = config["project"]["timezone"]
    # Ask for modest windows to keep the official report well below export limits.
    boundaries = [start_day] if existing else list(pd.date_range(start_day, end_day, freq="MS"))
    if not boundaries or boundaries[0] != start_day:
        boundaries.insert(0, start_day)
    sources, frames = [], []
    for lo, stop in zip(boundaries, boundaries[1:] + [end_day + pd.Timedelta(days=1)]):
        hi = stop - pd.Timedelta(days=1)
        config["data"].update(start_date=str(lo.date()), end_date=str(hi.date()))
        raw = existing or download_demand(config, PATHS.raw / f"{lo.date()}_{hi.date()}")
        meta = json.loads(raw.with_suffix(".csv.metadata.json").read_text(encoding="utf-8"))
        if meta["sha256"] != digest(raw):
            raise ValueError(f"Input digest mismatch for {raw.name}")
        frame = load_demand(raw, "UNI", tz)
        expected = pd.date_range(lo.tz_localize(tz), stop.tz_localize(tz),
                                 freq="30min", inclusive="left").tz_convert("UTC")
        if not pd.DatetimeIndex(frame.timestamp_utc).equals(expected):
            raise ValueError(f"Incomplete or mismatched market time range for {lo.date()}–{hi.date()}")
        if frame.demand_mw.count() == 0 or frame.demand_mw.dropna().lt(0).any():
            raise ValueError("Unexpected demand values")
        sources.append(meta)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False, float_format="%.6g", lineterminator="\n",
               compression={"method": "gzip", "mtime": 0, "compresslevel": 9})
    metadata = dict(region="UNI", unit="MW", timezone=tz, timestamp="interval start",
                    first_local_day=start, last_local_day=end, rows=len(out),
                    missing_demand=int(out.demand_mw.isna().sum()), sha256=digest(output), sources=sources)
    output.with_suffix(".manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{output.name}: {len(out):,} half-hours; {metadata['missing_demand']} unavailable demand values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--existing-raw", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/snapshots/uni_demand_2023_2025.csv.gz")
    args = parser.parse_args()
    build_snapshot(args.start, args.end, args.output, args.existing_raw)
