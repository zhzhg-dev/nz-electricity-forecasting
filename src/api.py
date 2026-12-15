"""Read-only point forecasts. No training, network downloads or user-provided model paths."""
from contextlib import closing
import sqlite3
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat

from src.ingestion.vintages import DATABASE, connect, utc
from src.models.monitor import live
from src.models.registry import HISTORY, SLOT, current, predict

app = FastAPI(title="NZ Electricity · UNI outlook", version="3.0.0")


class History(BaseModel):
    model_config = ConfigDict(extra="forbid")
    region: Literal["UNI"]
    history_start_utc: AwareDatetime
    issue_utc: AwareDatetime
    values_mw: list[Annotated[FiniteFloat, Field(ge=0, strict=True)]] = Field(
        min_length=HISTORY, max_length=HISTORY,
        description="Consecutive 30 min mean loads (MW), oldest first. Final slot ends at issue.")


class DelayedHistory(History):
    values_mw: list[Annotated[FiniteFloat, Field(ge=0, strict=True)] | None] = Field(
        min_length=HISTORY, max_length=HISTORY,
        description="Oldest first; use null for missing slots. Limits vary by endpoint.")


def active():
    try:
        return current()
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "No verified active model; build the registry first") from exc


@app.get("/health")
def health():
    return {"status": "ready", "version": active()[0]}


@app.get("/v1/model")
def model():
    key, meta, _ = active()
    return {"version": key, "history_slots": HISTORY, "slot_minutes": 30, **meta}


def parse(body, *, calendar_zone="UTC"):
    issue, start = utc(body.issue_utc), utc(body.history_start_utc)
    year = issue.tz_convert(calendar_zone).year
    if (issue != issue.floor(SLOT) or issue - start != HISTORY * SLOT
            or year < 2026 or year > 2100):
        raise HTTPException(422, f"Use aligned history ending exactly at issue (2026–2100 {calendar_zone})")
    grid = pd.date_range(start, periods=HISTORY, freq=SLOT)
    return issue, pd.Series(body.values_mw, index=grid, dtype=float)


@app.post("/v1/forecast")
def forecast(body: History):
    issue, loads = parse(body)
    key, _, bundle = active()
    rows = predict(bundle, loads)
    return dict(version=key, region=body.region, issue_utc=issue.isoformat(), unit="MW",
                mode="caller_supplied_complete_history", forecasts=rows)


@app.get("/v1/monitor")
def monitor():
    if not DATABASE.is_file():
        return {"status": "collector not started", "groups": []}
    with closing(connect()) as db:
        return live(db, pd.Timestamp.now(tz="UTC"))


@app.post("/v2/forecast")
def candidate_forecast(body: DelayedHistory):
    """Read-only shadow inference. At most 12 gaps total, including at most 7 trailing gaps."""
    from src.v4.model import predict_candidate, THRESHOLD
    from src.v4.release import load_candidate

    issue, loads = parse(body)
    try:
        key, bundle = load_candidate()
    except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(503, "No verified shadow candidate") from exc
    try:
        rows = predict_candidate(bundle, loads)
    except ValueError as exc:
        raise HTTPException(422, "History exceeds supported gaps or lacks seasonal references") from exc
    return dict(version=key, region=body.region, issue_utc=issue.isoformat(), unit="MW",
                mode="shadow_only", risk_threshold_mw=THRESHOLD,
                delay_minutes=int((issue-loads.last_valid_index()-SLOT)/pd.Timedelta(minutes=1)),
                missing_slots=int(loads.isna().sum()), forecasts=rows)


@app.get("/v2/shadow")
def shadow_monitor():
    from src.shadow import shadow_report
    if not DATABASE.is_file():
        return {"status": "collector not started", "groups": []}
    with closing(connect()) as db:
        return shadow_report(db, pd.Timestamp.now(tz="UTC"))


class ProfileRequest(DelayedHistory):
    cutoff_utc: AwareDatetime = Field(description="Observed decision time, within the issue slot.")


@app.post("/v3/outlook")
def profile(body: ProfileRequest):
    """49 half-hour starts 0..24 h. Not recorded. Mask the open interval with null.

    Up to 6 interior gaps and 12 trailing gaps; 8–12 trailing gaps require review.
    """
    from src.v5.service import advisory
    _, loads = parse(body, calendar_zone="Pacific/Auckland")
    try:
        result = advisory(loads, utc(body.cutoff_utc))
    except ValueError as exc:
        if str(exc) in {"invalid_history", "invalid_timestamps", "invalid_grid", "unfinished_reading"}:
            raise HTTPException(422, "Use aligned UTC history and mask all unfinished periods") from exc
        if str(exc) == "no_readings":
            raise HTTPException(422, "No readings") from exc
        raise HTTPException(503, "Profile unavailable") from exc
    except (OSError, KeyError) as exc:
        raise HTTPException(503, "Unverified profile") from exc
    return result


@app.get("/v3/latest")
def pilot_outlook():
    """Return the last unexpired advisory only; no backfill or archive substitution."""
    from src.v5.service import DATABASE as PILOT, read_pilot, latest, now
    if PILOT.is_file():
        with closing(read_pilot(PILOT)) as db:
            result = latest(db, now())
            if result:
                return result
    raise HTTPException(503, "No unexpired pilot outlook")


@app.get("/v3/readiness")
def readiness(days: Annotated[int, Query(ge=1, le=365)] = 30):
    """Business-level readiness. /health separately tracks V1 model liveness."""
    from src.v5.service import DATABASE as PILOT, read_pilot, status, now
    if not PILOT.is_file():
        return {"state":"not_started", "release":"hold", "scheduled":0,
                "alerts":["Pilot offline. No real-time forecast."]}
    with closing(read_pilot(PILOT)) as db:
        return status(db, now(), days)


@app.get("/v3/availability")
def availability(days: Annotated[int, Query(ge=1, le=365)] = 7):
    """Read-only availability triage. Missing attempts alone do not identify a host outage."""
    from src.runtime.audit import audit
    from src.v5 import service
    if not service.DATABASE.is_file():
        return dict(state="not_started", scheduled=0, days=days, next_action="start_local_trial")
    try:
        with closing(service.read_pilot()) as db:
            db.execute("BEGIN")
            return audit(db, service.now(), days)
    except sqlite3.Error as exc:
        raise HTTPException(503, "Pilot ledger unavailable") from exc
