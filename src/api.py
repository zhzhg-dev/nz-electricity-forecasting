"""Read-only point forecasts. No training, network downloads or user-provided model paths."""
from contextlib import closing
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat

from src.ingestion.vintages import DATABASE, connect, utc
from src.models.monitor import live
from src.models.registry import HISTORY, SLOT, current, predict

app = FastAPI(title="NZ electricity · UNI demand", version="2.0.0")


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
        description="Oldest first; use null for missing slots (≤12 total, ≤7 consecutive at tail).")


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


def parse(body):
    issue, start = utc(body.issue_utc), utc(body.history_start_utc)
    if (issue != issue.floor(SLOT) or issue - start != HISTORY * SLOT
            or issue.year < 2026 or issue.year > 2100):
        raise HTTPException(422, "Use aligned history ending exactly at issue (2026–2100 UTC)")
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
    """Read-only shadow inference. Does not issue or save a forecast."""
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
