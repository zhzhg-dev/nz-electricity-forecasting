"""Finite live test: do current public EMI vintages still satisfy our model contracts?

The output describes this test only, not an issued forecast or a recoverable trial DB.
"""
import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd
import requests

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT
from src.models.registry import HISTORY, digest
from src.v5 import collector, profile, service
from src.v6 import long_gap, transport

FORMAT = "nz-emi-check-v1"
MARKER = "NZ_EMI_CHECK_V1="
MARGIN = pd.Timedelta(minutes=5)
LEAD = pd.Timedelta(minutes=8)  # cron minutes 22 and 52
START = pd.Timestamp("2026-12-24T10:00Z")
END = pd.Timestamp("2027-01-14T09:00Z")
CREDIT = ("www.emi.ea.govt.nz provided by the Electricity Authority (New Zealand). "
          "W_GD_C demand trends; UNI half-hourly GWh converted to MW. "
          "Derived model diagnostics, not official forecasts. "
          "https://www.emi.ea.govt.nz/LegalInformation")


def _interval(point):
    values = [float(point[key]) for key in ("p05", "p50", "p95")]
    if not all(math.isfinite(x) for x in values) or not 0 <= values[0] <= values[1] <= values[2]:
        raise ValueError("invalid_quantiles")
    return [round(x, 2) for x in values]


def _check_models(series, received, issue):
    if (series.empty or series.index.tz is None or series.index.has_duplicates
            or not series.index.is_monotonic_increasing
            or not series.index.equals(series.index.floor(SLOT))
            or series.index[-1]+SLOT > received
            or series.index[0] > issue-HISTORY*SLOT):
        raise ValueError("unexpected_history")
    loads = profile.request_window(series, received)
    if len(loads) != HISTORY or loads.index[-1]+SLOT != issue:
        raise ValueError("misaligned_input")
    reference = profile.forecast(loads, received)
    state = reference["status"]
    tail = reference["tail_slots"]
    expected = profile.assess(reference)
    if (utc(reference["issue_utc"]) != issue or
            ((state, reference["reason"]) != expected and
             (state, reference["reason"]) != ("blocked", "missing_anchor"))):
        raise ValueError("unexpected_gate")
    latest = loads.last_valid_index()
    if latest is None or latest+SLOT != utc(reference["last_end_utc"]):
        raise ValueError("mismatched_observation")
    last_mw = float(loads.loc[latest])
    if not math.isfinite(last_mw) or last_mw < 0:
        raise ValueError("invalid_load")
    check = dict(primary=state, reason=reference["reason"], model="none", tail_slots=tail,
                 gaps=reference["interior_gaps"], last_end_utc=reference["last_end_utc"],
                 age_min=reference["reading_age_min"], usable_slots=int(loads.count()),
                 last_mw=round(last_mw, 3))
    rows = reference["forecasts"]
    if state == "blocked":
        if rows:
            raise ValueError("blocked_with_forecast")
    else:
        if len(rows) != 49:
            raise ValueError("wrong_profile_length")
        for h, row in enumerate(rows):
            if utc(row["target_start_utc"]) != issue+h*SLOT or not 0 <= row["risk"] <= 1:
                raise ValueError("invalid_forecast")
            _interval(row)
        check.update(model="profile", version=reference["version"],
                     interval_mw=_interval(rows[12]))
    if reference["reason"] in ("long_delay", "stale_readings"):
        extra = long_gap.estimate(loads, received)
        if extra is not None:
            if not 8 <= tail <= 36 or extra["tail_slots"] != tail:
                raise ValueError("invalid_long_gap_tail")
            check.update(model="long_gap", version=extra["version"], interval_mw=_interval(extra))
    if check["model"] != "none":
        check["target_utc"] = (issue+12*SLOT).isoformat()
    return check


def _fetch(*, read_timeout, days=collector.FULL_DAYS):
    # Same official request as the collector, with its wall-time guard; no DB.
    return transport._download(read_timeout, False, days)


def _late_probe(fetch, started):
    """Connectivity only. Do not move a missed deadline or infer another forecast."""
    try:
        series, received, _, _ = fetch(read_timeout=12, days=collector.RECOVERY_DAYS)
        if utc(received) < started or series.dropna().empty:
            return dict(state="invalid", error="invalid_probe")
    except requests.RequestException as exc:
        return dict(state="unavailable", error=type(exc).__name__)
    except Exception as exc:
        return dict(state="invalid", error=type(exc).__name__)
    return dict(state="reachable")


def run(anchor, *, fetch=_fetch, clock=service.now, scheduled=False):
    anchor, started = utc(anchor), utc(clock())
    # A queued cron starting at :31 belongs to :30, not the next :00.
    # GitHub supplies the cron, not a unique nominal invocation timestamp.
    issue = (anchor+LEAD).floor(SLOT) if scheduled else anchor.floor(SLOT)+SLOT
    base = dict(format=FORMAT, started_utc=started.isoformat(), issue_utc=issue.isoformat(),
                window="in_window" if issue-MARGIN <= started < issue else "outside")

    def finish(state, **fields):
        end = utc(clock())
        if end < started:
            state, fields = "invalid", {"error": "clock_reversal"}
        elif state == "checked" and end >= issue:
            state, fields = "late", {"error": "computation_crossed_boundary"}
        elif state == "checked" and end < utc(fields["received_utc"]):
            state, fields = "invalid", {"error": "clock_reversal"}
        return dict(**base, state=state, finished_utc=end.isoformat(), **fields)

    if not START <= anchor < END or not START <= started < END:
        return finish("expired")
    if started < anchor:
        return finish("invalid", error="clock_reversal")
    if started >= issue:
        health = {}
        # Reserve 12 s read + 4 s connection + dispatch slack. No second
        # request if the original download or inference crossed its boundary.
        limit = min(issue+SLOT-MARGIN, END, anchor+pd.Timedelta(seconds=225))
        if scheduled and started+pd.Timedelta(seconds=20) <= limit:
            health["health"] = _late_probe(fetch, started)
        return finish("late", error="runner_setup", **health)
    try:
        series, received, raw, _ = fetch(read_timeout=35)
    except requests.RequestException as exc:
        return finish("unavailable", error=type(exc).__name__)
    except Exception as exc:
        return finish("invalid", error=type(exc).__name__)
    try:
        received = utc(received)
        if received < started:
            return finish("invalid", error="receipt_before_request")
        if received >= issue:
            return finish("late", error="receipt_crossed_boundary")
        info = _check_models(series, received, issue)
        return finish("checked", received_utc=received.isoformat(), source_sha256=digest(raw), **info)
    except Exception as exc:
        return finish("invalid", error=type(exc).__name__)


def summary(result):
    lines = [f"## EMI check: {result['state']}",
             f"Issue: {result['issue_utc']} | Check started: {result['started_utc']} "
             f"({result['window']})",
             "Independent test only. Not issued or eligible for V6 scoring."]
    if result["state"] == "late":
        lines.append("**Deadline missed.** No timely model check for this boundary.")
        if health := result.get("health"):
            detail = f" ({health['error']})" if "error" in health else ""
            lines.append(f"Post-deadline connectivity only: **{health['state']}**{detail}. "
                         "Not a receipt or a check of data freshness.")
        elif result.get("error") == "runner_setup":
            lines.append("No request made. EMI connectivity is unknown.")
    elif result["state"] == "unavailable":
        lines.append("**No usable response.** The workflow ran, but could not read EMI.")
    if result["state"] == "checked":
        lines += [f"Latest UNI mean: {result['last_mw']:,.1f} MW through {result['last_end_utc']}; "
                  f"age {result['age_min']:.1f} min at receipt.",
                  f"Primary: {result['primary']} ({result['reason']}). Checked: {result['model']}."]
        if result["model"] != "none":
            values = " / ".join(f"{v:,.2f}" for v in result["interval_mw"])
            lines.append(f"Six-hour test for {result['target_utc']}: P05 / P50 / P95 = {values} MW.")
    elif result.get("error"):
        lines.append(f"Diagnostic: {result['error']}")
    return "\n\n".join(lines)+"\n\n"+CREDIT+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", help="UTC job start, before setup")
    args = parser.parse_args()
    event = os.getenv("GITHUB_EVENT_NAME", "local")
    result = run(utc(args.anchor) if args.anchor else service.now(), scheduled=event == "schedule")
    result.update(event=event,
                  run_id=os.getenv("GITHUB_RUN_ID", "local"),
                  run_attempt=os.getenv("GITHUB_RUN_ATTEMPT", "1"))
    print(CREDIT)
    print(MARKER+json.dumps(result, allow_nan=False, separators=(",", ":")))
    if destination := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(destination).open("a", encoding="utf8") as output:
            output.write(summary(result))
    if destination := os.getenv("GITHUB_OUTPUT"):
        with Path(destination).open("a", encoding="utf8") as output:
            print("state="+result["state"], file=output)
            print("health="+result.get("health", {}).get("state", "not_run"), file=output)
    if result["state"] == "invalid":
        raise SystemExit(1)
    if result["state"] in ("unavailable", "late") and not os.getenv("GITHUB_OUTPUT"):
        print(f"::warning::EMI {result['state']}: no timely contract check; see the run summary.")


if __name__ == "__main__":
    main()
