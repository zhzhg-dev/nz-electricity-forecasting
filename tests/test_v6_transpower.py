"""Invented SCADA readings and local HTTP doubles only. No live HTML or network."""
from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from src.v6 import transpower as tp

STAMP = "01 Jan 2026 00:05"
SEEN = pd.Timestamp("2025-12-31T11:05Z")


def report(stamp=STAMP, *, cell=None, adjustment=0):
    samples = [[127, 122, 121, 120, 119, 118, 115],
               [271, 275, 279, 284, 289, 294, 308]]
    samples.extend([[30*i+j for j in range(7)] for i in range(3, 15)])
    names = ["Northland", "Auckland"] + [f"Area {i}" for i in range(3, 15)]
    rows = [["", "Current Zone Load"], ["", "as at", "minutes ago"],
            ["Location", stamp.split()[-1], "05", "10", "15", "20", "25", "30"]]
    rows += [[f"GZ{i}", name, *v] for i, (name, v) in enumerate(zip(names, samples), 1)]
    totals = [sum(col) for col in zip(*samples)]
    totals[-1] += adjustment
    rows.append(["", "Total", *totals])
    if cell:
        i, j, value = cell
        rows[i][j] = value
    html = f"<time>{stamp}</time><table>"
    for n, row in enumerate(rows):
        tag = "th" if n < 3 else "td"
        html += "<tr>" + "".join(f"<{tag}> {v} </{tag}>" for v in row) + "</tr>"
    return (html + "</table>").encode()


@pytest.mark.parametrize("stamp,utc", [
    (STAMP, SEEN),  # local midnight, preceding UTC year
    ("01 Jun 2026 12:00", pd.Timestamp("2026-06-01T00:00Z")),  # UTC midnight
])
def test_features_span_both_ends_of_reverse_time_series(stamp, utc):
    raw = report(stamp, adjustment=8)
    receipt = utc + pd.Timedelta(minutes=15)
    result = tp.parse(raw, receipt.tz_convert("Pacific/Auckland"))
    assert result == dict(observed_utc=utc.isoformat(), received_utc=receipt.isoformat(),
                          source_sha256=sha256(raw).hexdigest(),
                          gz1_mean_mw=pytest.approx(842/7), gz1_delta_mw=12,
                          gz2_mean_mw=pytest.approx(2000/7), gz2_delta_mw=-37)


@pytest.mark.parametrize("stamp", [
    "05 Apr 2026 02:05",  # ambiguous, NZDT ends
    "27 Sep 2026 02:35",  # nonexistent, NZDT starts
    "01 Jan 2026 00:03",  # not a five-minute observation
])
def test_clock_must_be_unambiguous_and_aligned(stamp):
    with pytest.raises(ValueError, match="zone_clock"):
        tp.parse(report(stamp), SEEN)


@pytest.mark.parametrize("offset", [-1, 901])
def test_future_or_stale_timestamp(offset):
    with pytest.raises(ValueError, match="zone_age"):
        tp.parse(report(), SEEN+pd.Timedelta(seconds=offset))


@pytest.mark.parametrize("cell,reason", [
    ((0, 1, "Other report"), "zone_table"),
    ((2, 1, "00:10"), "zone_columns"),
    ((2, 2, "30"), "zone_columns"),
    ((3, 1, "Auckland"), "zone_identity"),
    ((4, 0, "GZ1"), "zone_identity"),
    ((11, 0, "GZ10"), "zone_identity"),
    ((5, 8, "N/A"), "zone_values"),
    ((3, 2, "-1"), "zone_values"),
    ((17, 1, "Mean"), "zone_columns"),
    ((17, 2, 0), "zone_total"),
])
def test_bad_schema_or_zone_identity(cell, reason):
    with pytest.raises(ValueError, match=reason):
        tp.parse(report(cell=cell), SEEN)


def test_reject_duplicate_table_missing_timestamp_and_unbalanced_oldest_column():
    raw = report()
    for bad, reason in [(raw+raw, "zone_table"), (raw[raw.index(b"<table>"):], "zone_timestamp"),
                        (report(adjustment=-9), "zone_total")]:
        with pytest.raises(ValueError, match=reason):
            tp.parse(bad, SEEN)


@pytest.fixture
def reply(monkeypatch):
    class Response:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8"}
        chunks = [report()[:31], report()[31:]]
        requests = 0
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def raise_for_status(self):
            if self.status_code >= 400:
                raise tp.requests.HTTPError()

        def iter_content(self, size):
            assert size == 8192
            yield from self.chunks

        def get(self, url, **kwargs):
            self.requests += 1
            assert url == tp.URL and kwargs["stream"] and not kwargs["allow_redirects"]
            assert kwargs["timeout"] == (4, 10)
            return self

    response = Response()
    monkeypatch.setattr(tp.requests, "get", response.get)
    yield response
    assert response.requests == 1 and response.closed


def test_receipt_time_after_download_and_exact_size_limit(reply, monkeypatch):
    monkeypatch.setattr(tp, "MAX_BYTES", len(report()))

    def received():
        assert reply.closed
        return SEEN

    assert tp.fetch(received) == tp.parse(report(), SEEN)


@pytest.mark.parametrize("status,content", [(302, "text/html"), (200, "application/json"),
                                             (204, None), (200, None), (503, "text/html")])
def test_bad_http_responses(reply, status, content):
    reply.status_code = status
    reply.headers = {"content-type": content} if content else {}
    with pytest.raises(tp.requests.HTTPError if status == 503 else ValueError):
        tp.fetch(lambda: pytest.fail("unexpected receipt"))


@pytest.mark.parametrize("oversized", [False, True])
def test_reject_cumulative_size_or_elapsed_time_over_budget(reply, monkeypatch, oversized):
    if oversized:
        monkeypatch.setattr(tp, "MAX_BYTES", len(report())-1)
    else:
        ticks = iter([1., 3., 16.01])
        monkeypatch.setattr(tp, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    with pytest.raises(ValueError, match="zone_budget"):
        tp.fetch(lambda: pytest.fail("unexpected receipt"))


def test_slow_sensor_does_not_block_collector_or_start_parallel_downloads(monkeypatch):
    from threading import Event

    release = Event()
    calls = []

    def stuck(clock):
        calls.append(clock())
        release.wait(timeout=2)
        return {"ignored": True}

    monkeypatch.setattr(tp, "fetch", stuck)
    monkeypatch.setattr(tp, "WAIT_SECONDS", .05)
    try:
        with pytest.raises(TimeoutError, match="zone_wait"):
            tp.bounded_fetch(lambda: SEEN)
        assert tp.busy()
        with pytest.raises(TimeoutError, match="zone_busy"):
            tp.bounded_fetch(lambda: SEEN)
    finally:
        release.set()
        assert tp._BUSY.acquire(timeout=2)
        tp._BUSY.release()
    assert calls == [SEEN]
    assert not tp.busy()
