"""Time-bounded EMI reads. Network workers never receive a SQLite handle."""
from queue import Empty, SimpleQueue
from threading import Lock, Thread
import time
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import requests
from urllib3.exceptions import ReadTimeoutError

from src.ingestion.vintages import as_of
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import HISTORY
from src.v5 import collector, service

_BUSY = Lock()
RECENT = pd.Timedelta(hours=12)


def reduced_retries(db, due):
    """Use the previous two elapsed windows, so a restart preserves the policy."""
    windows = db.execute("""
        SELECT issue, count(*), sum(CASE WHEN state='failed' AND reason IN
            ('source:ReadTimeout','source:ConnectTimeout','source:Timeout')
            THEN 1 ELSE 0 END)
        FROM attempts WHERE issue IN (?,?) GROUP BY issue
    """, ((due-2*SLOT).value, (due-SLOT).value)).fetchall()
    if len(windows) != 2 or not all(n == timeouts and n >= 2 for _, n, timeouts in windows):
        return False
    # A successful startup probe in the interim also closes the incident.
    return not db.execute("SELECT 1 FROM receipts WHERE seen>=? AND seen<? LIMIT 1",
                          ((due-SLOT).value, due.value)).fetchone()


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


def _failure(error):
    """Stable categories, never log an exception message or response body."""
    if isinstance(error, requests.ConnectTimeout):
        return "connect"
    if isinstance(error, requests.ReadTimeout):
        if error.args == ("emi_previous_download_busy",):
            return "busy"
        if error.args == ("emi_total_budget",):
            return "total"
        return "read"
    if isinstance(error, requests.HTTPError):
        return "http"
    if isinstance(error, requests.ConnectionError) and any(
            isinstance(cause, ReadTimeoutError) for cause in error.args):
        return "body"
    return "network" if isinstance(error, requests.RequestException) else "invalid"


def receive(db, due, attempt, stopped, stats, *, reduced=False):
    """Construct the download callable used by the existing single-writer ingest."""
    stamp = service.now()
    last = anchor(db, stamp, due) if attempt == (2 if reduced else 3) else None
    days = collector.RECOVERY_DAYS if last is not None else collector.FULL_DAYS
    stats.update(route="all" if attempt == 2 else "wholesale", days=days, reduced=reduced)

    def fetch(*, read_timeout, alternate):
        start = service.now()
        # Leave five seconds for checking, recording and inference after the
        # four-second connection allowance, even when waking up late.
        timeout = min(read_timeout, (due-start).total_seconds()-9)
        if stopped():
            stats["failure"] = "stopped"
            raise requests.ReadTimeout("emi_stopped")
        if timeout <= 0:
            stats["failure"] = "budget"
            raise requests.ReadTimeout("emi_no_budget")
        before = time.monotonic()
        try:
            report = _download(timeout, alternate, days)
        except Exception as exc:
            stats["failure"] = _failure(exc)
            raise
        finally:
            stats["elapsed_ms"] = int((time.monotonic()-before)*1000)
        series, seen, raw, _ = report
        if stopped():
            stats["failure"] = "stopped"
            raise requests.ReadTimeout("emi_stopped")
        if not start <= seen <= service.now() < due:
            stats["failure"] = "clock"
            raise requests.ReadTimeout("emi_outside_deadline")
        if last is not None:
            midnight = start.tz_convert(ZONE).normalize()-pd.DateOffset(days=days)
            if (series.empty or series.index[0] != midnight or series.index[-1] < last
                    or not series.index.equals(pd.date_range(series.index[0], series.index[-1], freq=SLOT))
                    or series.index[-1]+SLOT > seen or series.dropna().empty):
                stats["failure"] = "invalid"
                raise ValueError("incomplete_recovery_report")
        stats.update(size_bytes=len(raw), report_slots=len(series))
        return report

    return fetch
