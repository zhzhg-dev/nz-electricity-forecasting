"""Read-only point forecasts. No training, network downloads or user-provided model paths."""
from contextlib import closing
from functools import lru_cache
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat

from src.ingestion.vintages import DATABASE, connect, utc
from src.models.monitor import live
from src.models.registry import HISTORY, SLOT, load, predict

app = FastAPI(title="NZ electricity · UNI point forecast", version="1.0.0")


class History(BaseModel):
    model_config = ConfigDict(extra="forbid")
    region: Literal["UNI"]
    history_start_utc: AwareDatetime
    issue_utc: AwareDatetime
    values_mw: list[Annotated[FiniteFloat, Field(ge=0, strict=True)]] = Field(
        min_length=HISTORY, max_length=HISTORY,
        description="Consecutive 30 min mean loads (MW), oldest first. Final slot ends at issue.")


@lru_cache(maxsize=1)
def active():
    try:
        return load()
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "No verified active model; build the registry first") from exc


@app.get("/health")
def health():
    return {"status": "ready", "version": active()[0]}


@app.get("/v1/model")
def model():
    key, meta, _ = active()
    return {"version": key, "history_slots": HISTORY, "slot_minutes": 30, **meta}


@app.post("/v1/forecast")
def forecast(body: History):
    issue, start = utc(body.issue_utc), utc(body.history_start_utc)
    if (issue != issue.floor(SLOT) or issue - start != HISTORY * SLOT
            or issue.year < 2026 or issue.year > 2100):
        raise HTTPException(422, "Use aligned history ending exactly at issue (2026–2100 UTC)")
    grid = pd.date_range(start, periods=HISTORY, freq=SLOT)
    key, _, bundle = active()
    rows = predict(bundle, pd.Series(body.values_mw, index=grid))
    return dict(version=key, region=body.region, issue_utc=issue.isoformat(), unit="MW",
                mode="caller_supplied_complete_history", forecasts=rows)


@app.get("/v1/monitor")
def monitor():
    if not DATABASE.is_file():
        return {"status": "collector not started", "groups": []}
    with closing(connect()) as db:
        return live(db, pd.Timestamp.now(tz="UTC"))
