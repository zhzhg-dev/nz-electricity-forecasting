"""Private, indicative Transpower load features. No HTML archive or EMI substitution."""
from datetime import datetime
from html.parser import HTMLParser
from queue import Empty, SimpleQueue
import re
from threading import Lock, Thread
import time

import pandas as pd
import requests

from src.ingestion.vintages import utc
from src.models.demand_v2 import ZONE
from src.models.registry import digest

URL = "https://www.transpower.co.nz/system-operator/live-system-and-market-data/load-operational-zone"
AGE_LIMIT = pd.Timedelta(minutes=15)
MAX_BYTES = 512_000
WAIT_SECONDS = 18
_BUSY = Lock()
FIELDS = ("gz1_mean_mw", "gz1_delta_mw", "gz2_mean_mw", "gz2_delta_mw")


class _Report(HTMLParser):
    """The table contains two text columns and seven reverse-chronological samples."""

    def __init__(self):
        super().__init__()
        self.tables = []
        self.rows = self.row = self.cell = self.stamp = self.date = None

    def handle_starttag(self, tag, attrs):
        if tag == "time":
            self.date = []
        elif tag == "table":
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.row = []
        elif tag in ("th", "td") and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.date is not None:
            self.date.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "time" and self.date is not None:
            self.stamp = "".join(self.date).strip()
            self.date = None
        elif tag in ("th", "td") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.rows is not None:
            if self.rows and self.rows[0] == ["", "Current Zone Load"]:
                self.tables.append((self.stamp, self.rows))
            self.rows = self.stamp = None


def _timestamp(stamp):
    # Avoid the process locale for English month abbreviations. Do not guess the DST fold.
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    try:
        day, month, year, hhmm = stamp.split()
        local = datetime.strptime(f"{year}-{months.index(month)+1}-{day} {hhmm}", "%Y-%m-%d %H:%M")
    except (ValueError, AttributeError) as exc:
        raise ValueError("zone_timestamp") from exc
    result = pd.Timestamp(local).tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT")
    if pd.isna(result) or result.minute % 5:
        raise ValueError("zone_clock")
    return result.tz_convert("UTC")


def _values(row):
    if len(row) != 9 or not all(re.fullmatch(r"[0-9]{1,5}", v) for v in row[2:]):
        raise ValueError("zone_values")
    return [int(v) for v in row[2:]]


def parse(raw, received):
    received = utc(received)
    parser = _Report()
    parser.feed(raw.decode("utf-8", errors="strict"))
    parser.close()
    if len(parser.tables) != 1:
        raise ValueError("zone_table")
    stamp, rows = parser.tables[0]
    observed = _timestamp(stamp)
    if not pd.Timedelta(0) <= received-observed <= AGE_LIMIT:
        raise ValueError("zone_age")
    if (len(rows) != 18 or rows[1] != ["", "as at", "minutes ago"]
            or rows[2] != ["Location", stamp.split()[-1], "05", "10", "15", "20", "25", "30"]
            or rows[-1][:2] != ["", "Total"]):
        raise ValueError("zone_columns")
    zones = {}
    names = {1: "Northland", 2: "Auckland"}
    for idx, row in enumerate(rows[3:-1], start=1):
        if len(row) != 9 or row[0] != f"GZ{idx}" or (idx in names and row[1] != names[idx]):
            raise ValueError("zone_identity")
        zones[idx] = _values(row)
    totals = _values(rows[-1])
    # 14 rounded components plus the independently rounded total.
    for k, total in enumerate(totals):
        if not total or abs(sum(series[k] for series in zones.values())-total) > 8:
            raise ValueError("zone_total")
    features = {}
    for idx in (1, 2):
        samples = zones[idx]
        if min(samples) <= 0:
            raise ValueError("zone_missing")
        features[f"gz{idx}_mean_mw"] = sum(samples)/len(samples)
        features[f"gz{idx}_delta_mw"] = samples[0]-samples[-1]
    return dict(observed_utc=observed.isoformat(), received_utc=received.isoformat(),
                source_sha256=digest(raw), **features)


def fetch(clock):
    """Bound one best-effort request. Never follow off-site redirects or retry."""
    started = time.monotonic()
    body = bytearray()
    with requests.get(URL, stream=True, timeout=(4, 10), allow_redirects=False,
                      headers={"User-Agent": "nz-electricity-forecasting/6 (research)"}) as response:
        response.raise_for_status()
        media = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if response.status_code != 200 or media != "text/html":
            raise ValueError("zone_response")
        for chunk in response.iter_content(8192):
            body.extend(chunk)
            if len(body) > MAX_BYTES or time.monotonic()-started > 15:
                raise ValueError("zone_budget")
    return parse(bytes(body), clock())


def busy():
    """A timed-out worker may still be blocked in DNS or streaming I/O."""
    return _BUSY.locked()


def bounded_fetch(clock):
    """Bound the collector's wait independently of DNS / streaming socket timeouts.

    This daemon has no ledger access. A late answer is discarded, and another
    fetch cannot start in this process while a timed-out request is in flight.
    """
    if not _BUSY.acquire(blocking=False):
        raise TimeoutError("zone_busy")
    answers = SimpleQueue()

    def download():
        try:
            result = fetch(clock)
        except Exception as exc:
            result = exc
        finally:
            _BUSY.release()
        answers.put(result)

    try:
        Thread(target=download, name="zone-load", daemon=True).start()
    except Exception:
        _BUSY.release()
        raise
    try:
        result = answers.get(timeout=WAIT_SECONDS)
    except Empty as exc:
        raise TimeoutError("zone_wait") from exc
    if isinstance(result, Exception):
        raise result
    return result
