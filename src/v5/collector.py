"""Single-writer pilot. Run once by default. Use --loop for a supervised service."""
import argparse
from contextlib import closing
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import pandas as pd
import requests

from src.ingestion.emi import load_demand
from src.ingestion.vintages import record
from src.models.demand_v2 import SLOT, ZONE
from src.runtime.state import writer
from src.v5.service import DATABASE, now, observe, open_pilot, read_pilot, status

URL = "https://www.emi.ea.govt.nz/Wholesale/Download/DataReport/CSV/W_GD_C"
ALL_URL = "https://www.emi.ea.govt.nz/All/Download/DataReport/CSV/W_GD_C"
FULL_DAYS = 32
RECOVERY_DAYS = 9


class TemporaryReportError(requests.HTTPError):
    """Distinguish retryable upstream failures in the append-only attempt log."""


def fetch(*, read_timeout=14, alternate=False, days=FULL_DAYS):
    if days not in (FULL_DAYS, RECOVERY_DAYS):
        raise ValueError("invalid_report_range")
    date = now().tz_convert(ZONE).date()
    start = date-pd.Timedelta(days=days)
    params = dict(DateFrom=start.strftime("%Y%m%d"), DateTo=date.strftime("%Y%m%d"),
                  RegionType="ZONE", TimeScale="TP", Show="Gwh", _rsdr="", _si="v|0")
    with requests.get(ALL_URL if alternate else URL, params=params, timeout=(4, read_timeout), stream=True,
                      headers={"User-Agent":"nz-electricity-forecasting/5.0"}) as resp:
        if resp.status_code in (502, 503, 504) and "Retry-After" not in resp.headers:
            raise TemporaryReportError(response=resp)
        resp.raise_for_status()
        if "text/csv" not in resp.headers.get("content-type",""):
            raise ValueError("invalid_content_type")
        data = bytearray()
        for chunk in resp.iter_content(65536):
            data.extend(chunk)
            if len(data) > 5_000_000:
                raise ValueError("oversized_receipt")
        source = resp.url
    received = now()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"demand.csv"
        path.write_bytes(data)
        s = load_demand(path,"UNI",ZONE).set_index("timestamp_utc").demand_mw
    if (s.empty or s.index.has_duplicates or not s.index.equals(s.index.floor(SLOT))
            or not s.index.is_monotonic_increasing or (s.dropna() < 0).any()
            or not (s.index.to_series().diff() == SLOT).any()):
        raise ValueError("invalid_EMI_series")
    return s[s.index+SLOT <= received], received, bytes(data), source


def ingest(db, *, read_timeout=14, alternate=False, download=None):
    return record(db, *(download or fetch)(read_timeout=read_timeout, alternate=alternate))


def next_start(stamp):
    margin = pd.Timedelta(minutes=5)
    return (stamp+margin).floor(SLOT)+SLOT-margin


def schedule(days):
    start = next_start(now())
    end = start+pd.Timedelta(days=days) if days is not None else None
    while end is None or start < end:
        stamp = now()
        if stamp < start:
            time.sleep((start-stamp).total_seconds())
            continue
        if stamp >= start.ceil(SLOT):
            # Woke from suspend. Skip expired slots, but keep the current valid
            # five-minute issuance window, even if we woke exactly at :25/:55.
            logging.error("Missed scheduled boundary %s", start.ceil(SLOT))
            start = stamp.floor(SLOT) + SLOT - pd.Timedelta(minutes=5)
            continue
        yield start
        start += SLOT
    time.sleep(max(0., ((end-SLOT).ceil(SLOT)-now()).total_seconds()))


def collect(*, loop=False, days=None):
    """At most one scheduler per local database. Never backfill missed boundaries."""
    if days is not None and (not loop or not 1 <= days <= 365):
        raise ValueError("Use 1–365 days with scheduled collection")
    with writer(DATABASE), closing(open_pilot(DATABASE)) as db:
        for _ in schedule(days) if loop else (None,):
            try:
                result = observe(db, ingest)
                print(json.dumps(result), flush=True)
            except (OSError, ValueError, RuntimeError) as exc:
                if not loop:
                    raise
                logging.error("No forecast: %s",type(exc).__name__)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--loop", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--check", action="store_true", help="Exit nonzero on stale heartbeat")
    args = parser.parse_args()
    if args.status or args.check:
        if not DATABASE.is_file():
            raise SystemExit("No pilot database")
        with closing(read_pilot()) as db:
            result = status(db, now())
        print(json.dumps(result, allow_nan=False))
        if args.check and (result["state"] not in ("ready","delayed") or result["alerts"]):
            raise SystemExit(1)
        return
    collect(loop=args.loop)


if __name__ == "__main__":
    main()
