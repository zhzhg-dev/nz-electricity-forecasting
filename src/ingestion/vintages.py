"""Polling ledger: append a receipt for every fetch and events only for changed slots."""
import argparse
import json
import logging
import sqlite3
import time
import zlib
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests

from src.config import PATHS, load_config
from src.ingestion.emi import download_demand, load_demand
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import digest

DATABASE = PATHS.interim / "observations" / "uni.sqlite3"


def connect(path=DATABASE):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=20)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS bodies (hash TEXT PRIMARY KEY, compressed BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS receipts (seen INTEGER PRIMARY KEY, hash TEXT, url TEXT);
        CREATE TABLE IF NOT EXISTS events (slot INTEGER, seen INTEGER, mw REAL,
                                            PRIMARY KEY(slot, seen));
        CREATE TABLE IF NOT EXISTS issued_v1 (issue INTEGER PRIMARY KEY, created INTEGER,
                                            latest INTEGER, version TEXT, predictions TEXT);
    """)
    for table in ("bodies", "receipts", "events", "issued_v1"):
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS block_{op}_{table} BEFORE {op} ON {table}
                         BEGIN SELECT RAISE(ABORT, 'Append only'); END""")
    return db


def utc(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None or pd.isna(stamp):
        raise ValueError("Timezone required")
    return stamp.tz_convert("UTC")


def as_of(db, when):
    """Use UTC nanoseconds, including the end of the slot and the first local observation."""
    stamp = utc(when)
    rows = db.execute("""
        SELECT slot,mw FROM (
          SELECT slot,mw,row_number() OVER (PARTITION BY slot ORDER BY seen DESC) AS rank
          FROM events WHERE seen<=? AND slot<=?
        ) WHERE rank=1 ORDER BY slot
    """, (stamp.value, (stamp - SLOT).value)).fetchall()
    return pd.Series([v for _, v in rows], index=pd.to_datetime([s for s, _ in rows], utc=True),
                     dtype=float, name="demand_mw")


def record(db, series, seen, raw, url):
    seen = utc(seen)
    index = series.index
    if (series.empty or index.tz is None or index.has_duplicates or index.hasnans
            or not index.equals(index.floor(SLOT)) or np.isinf(series).any() or (series < 0).any()):
        raise ValueError("Bad source grid or value")
    series = series.loc[index + SLOT <= seen]
    if series.dropna().empty:
        raise ValueError("No completed observations")
    with db:
        db.execute("BEGIN IMMEDIATE")
        last = db.execute("SELECT max(seen) FROM receipts").fetchone()[0]
        cutoff = db.execute("SELECT max(created) FROM issued_v1").fetchone()[0]
        if any(x is not None and x >= seen.value for x in (last, cutoff)):
            raise ValueError("Receipts must be strictly chronological")
        previous = as_of(db, seen)
        old = previous.reindex(series.index)
        changes = series[~(series.index.isin(previous.index) &
                           (series.eq(old) | (series.isna() & old.isna())))]
        key = digest(raw)
        db.execute("INSERT OR IGNORE INTO bodies VALUES (?,?)", (key, zlib.compress(raw)))
        db.execute("INSERT INTO receipts VALUES (?,?,?)", (seen.value, key, url))
        db.executemany("INSERT INTO events VALUES (?,?,?)", [
            (slot.value, seen.value, None if pd.isna(v) else float(v)) for slot, v in changes.items()
        ])
    latest = series.dropna().index.max() + SLOT
    return dict(observed_utc=seen.isoformat(), last_end_utc=latest.isoformat(), sha256=key,
                source=url, complete=int(series.count()), changed=len(changes),
                revised=int(changes.index.isin(previous.index).sum()),
                delay_minutes=round((seen - latest).total_seconds() / 60, 1))


def poll(db, days=35):
    config = load_config()
    today = pd.Timestamp.now(tz=ZONE).date()
    config["data"].update(start_date=str(today - pd.Timedelta(days=days)), end_date=str(today))
    with TemporaryDirectory() as temp:
        path = download_demand(config, Path(temp), refresh=True)
        receipt = json.loads(path.with_suffix(".csv.metadata.json").read_text())
        values = load_demand(path, "UNI", ZONE).set_index("timestamp_utc").demand_mw
        return record(db, values, receipt["downloaded_at_utc"], path.read_bytes(), receipt["source_url"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", action="store_true", help="Repeat at :25 and :55 UTC")
    parser.add_argument("--issue", action="store_true", help="Also record the next boundary forecast")
    args = parser.parse_args()
    if args.issue:
        from src.operations import issue_next
        from src.models.registry import load
        key, _, bundle = load()
    with closing(connect()) as db:
        while True:
            try:
                result = poll(db)
                if args.issue:
                    result["forecast"] = issue_next(db, key, bundle)
                print(json.dumps(result), flush=True)
            except (requests.RequestException, ValueError) as error:
                if not args.loop:
                    raise
                logging.warning("Poll/forecast skipped: %s", error)
            if not args.loop:
                break
            now = pd.Timestamp.now(tz="UTC")
            margin = pd.Timedelta(minutes=5)
            time.sleep(max(1, ((now + margin).ceil(SLOT) - margin - now).total_seconds()))


if __name__ == "__main__":
    main()
