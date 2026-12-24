"""Time-bounded EMI reads. Network workers never receive a SQLite handle."""
from queue import Empty, SimpleQueue
from threading import Lock, Thread
import time
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import requests

from src.ingestion.vintages import as_of
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import HISTORY
from src.v5 import collector, service

_BUSY = Lock()
RECENT = pd.Timedelta(hours=12)


def _full(url, seen):
    if not url or url.partition("?")[0] not in (collector.URL, collector.ALL_URL):
        return False
    args = parse_qs(urlsplit(url).query)
    try:
        start, end = (pd.to_datetime(args[name][0], format="%Y%m%d")
                      for name in ("DateFrom", "DateTo"))
    except (KeyError, ValueError):
        return False
    received = pd.Timestamp(seen, tz="UTC").tz_convert(ZONE)
    return ((end-start).days == collector.FULL_DAYS and end.date() == received.date()
            and args.get("RegionType") == ["ZONE"] and args.get("TimeScale") == ["TP"]
            and args.get("Show") == ["Gwh"])


def anchor(db, started, due):
    """A previous short recovery cannot bootstrap another one on its own."""
    sources = db.execute("SELECT url,seen FROM receipts WHERE seen BETWEEN ? AND ? ORDER BY seen DESC",
                         ((started-RECENT).value, started.value))
    if not any(_full(*row) for row in sources):
        return None
    old = as_of(db, started)
    first = due-HISTORY*SLOT
    last = old.last_valid_index()
    if last is None or last < due-pd.Timedelta(days=2) or last < first:
        return None
    # Never turn an empty or severely fragmented cold start into a complete feed.
    if old.reindex(pd.date_range(first, last, freq=SLOT)).isna().sum() > 6:
        return None
    return last


def _download(seconds, alternate, days):
    """Bound total wait, including DNS, redirects, parser and trickling bytes."""
    if not _BUSY.acquire(blocking=False):
        raise requests.ReadTimeout("emi_previous_download_busy")
    result = SimpleQueue()

    def request():
        try:
            value = collector.fetch(read_timeout=seconds, alternate=alternate, days=days)
        except Exception as exc:
            value = exc
        finally:
            _BUSY.release()
        result.put(value)

    try:
        Thread(target=request, daemon=True, name="emi-report").start()
    except Exception:
        _BUSY.release()
        raise
    try:
        value = result.get(timeout=seconds+4)
    except Empty as exc:
        raise requests.ReadTimeout("emi_total_budget") from exc
    if isinstance(value, Exception):
        raise value
    return value


def busy():
    return _BUSY.locked()


def receive(db, due, attempt, stopped, stats):
    """Construct the download callable used by the existing single-writer ingest."""
    stamp = service.now()
    last = anchor(db, stamp, due) if attempt == 3 else None
    days = collector.RECOVERY_DAYS if last is not None else collector.FULL_DAYS
    stats.update(route="all" if attempt == 2 else "wholesale", days=days)

    def fetch(*, read_timeout, alternate):
        start = service.now()
        # Leave five seconds for checking, recording and inference after the
        # four-second connection allowance, even when waking up late.
        timeout = min(read_timeout, (due-start).total_seconds()-9)
        if stopped() or timeout <= 0:
            raise requests.ReadTimeout("emi_no_budget")
        before = time.monotonic()
        try:
            report = _download(timeout, alternate, days)
        finally:
            stats["elapsed_ms"] = int((time.monotonic()-before)*1000)
        series, seen, raw, _ = report
        if stopped() or not start <= seen <= service.now() < due:
            raise requests.ReadTimeout("emi_outside_deadline")
        if last is not None:
            midnight = start.tz_convert(ZONE).normalize()-pd.DateOffset(days=days)
            if (series.empty or series.index[0] != midnight or series.index[-1] < last
                    or not series.index.equals(pd.date_range(series.index[0], series.index[-1], freq=SLOT))
                    or series.index[-1]+SLOT > seen or series.dropna().empty):
                raise ValueError("incomplete_recovery_report")
        stats.update(size_bytes=len(raw), report_slots=len(series))
        return report

    return fetch
