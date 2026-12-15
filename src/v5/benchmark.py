"""Compare a licensed UNI demand archive against V5's 6h, five-slot-gap replay.

The benchmark is opt-in. Never substitute actuals, prices, or national totals.
"""
from __future__ import annotations

import argparse
import io
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import DATES, block_bounds

PRIMARY = PATHS.reports / "v5_primary.csv.gz"
TARGET = "target_start_utc"
ISSUED, PUBLISHED, SEEN = "provider_issue_utc", "published_utc", "first_received_utc"
SPEC = {"scope": "W_GD_C:ZONE:UNI", "unit": "MW", "period_minutes": "30",
        "measure": "interval_mean"}
COLUMNS = ["provider", *SPEC, TARGET, ISSUED, PUBLISHED, SEEN, "version", "source_sha256",
           "forecast_mw"]
ID = r"[A-Za-z0-9][A-Za-z0-9._ :+-]{0,127}"


def _utc(series):
    text = series.astype(str)
    if not text.str.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d{1,9})?(?:Z|\+00:00)").all():
        raise ValueError("Explicit UTC instants required (Z or +00:00)")
    return pd.to_datetime(text, format="ISO8601", utc=True, errors="raise")


def primary(raw):
    fields = ["issue_utc", TARGET, "horizon_hours", "delay_slots", "p50", "actual_mw"]
    df = pd.read_csv(io.BytesIO(raw), compression="gzip", usecols=fields)
    df["issue_utc"], df[TARGET] = _utc(df.issue_utc), _utc(df[TARGET])
    # The published comparison deliberately excludes cross-window targets.
    grid = pd.DatetimeIndex(np.concatenate([
        pd.date_range(boundary(a), boundary(b)-13*SLOT, freq=SLOT).to_numpy()
        for a, b in DATES.values()]))
    values = df[["p50", "actual_mw"]].to_numpy()
    if (not grid.equals(pd.DatetimeIndex(df.issue_utc)) or not np.isfinite(values).all()
            or (values < 0).any() or not (df[TARGET] == df.issue_utc + 12*SLOT).all()
            or not df.horizon_hours.eq(6).all() or not df.delay_slots.eq(5).all()):
        raise ValueError("Incomplete or incompatible V5 primary replay")
    return df.assign(cutoff_utc=df.issue_utc - pd.Timedelta(minutes=5))


def validate(raw, provider, now):
    if not re.fullmatch(ID, provider) or provider != provider.strip():
        raise ValueError("Invalid provider name")
    data = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    if set(data) != set(COLUMNS):
        raise ValueError(f"Expected only these columns: {COLUMNS}")
    for key, expected in {"provider": provider, **SPEC}.items():
        if not data[key].eq(expected).all():
            raise ValueError("Incompatible " + key)
    if (not data.source_sha256.str.fullmatch("[0-9a-f]{64}").all()
            or not data.version.str.fullmatch(ID).all()):
        raise ValueError("Require valid version and source SHA-256")
    for field in (TARGET, ISSUED, PUBLISHED, SEEN):
        data[field] = _utc(data[field])
    if (not data[TARGET].dt.floor(SLOT).eq(data[TARGET]).all() or (data[TARGET] > now - SLOT).any()
            or (data[ISSUED] >= data[TARGET]).any() or (data[ISSUED] > data[PUBLISHED]).any()
            or (data[PUBLISHED] > data[SEEN]).any() or (data[SEEN] > now).any()):
        raise ValueError("Invalid interval or publication chronology")
    values = pd.to_numeric(data.forecast_mw, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite nonnegative MW")
    data["forecast_mw"] = values
    # A revision must carry both an unambiguous version and publication instant.
    data = data.drop_duplicates()
    if (data.duplicated([TARGET, ISSUED, "version"]).any()
            or data.duplicated([TARGET, ISSUED, PUBLISHED]).any()):
        raise ValueError("Conflicting duplicate or ambiguous revision")
    return data


def evaluate(raw, provider, *, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    replay = PRIMARY.read_bytes()
    grid = primary(replay)
    versions = validate(raw, provider, now)
    relevant = versions.merge(grid[[TARGET, "cutoff_utc"]], on=TARGET, validate="many_to_one")
    timely = relevant[relevant[SEEN] <= relevant.cutoff_utc]
    chosen = timely.sort_values([ISSUED, PUBLISHED]).drop_duplicates(TARGET, keep="last")
    ledger = grid.merge(chosen.drop(columns="cutoff_utc"), on=TARGET, how="left", validate="1:1")
    ledger["status"] = np.select(
        [ledger[SEEN].notna(), ledger[TARGET].isin(relevant[TARGET])],
        ["paired", "late_only"], default="missing")
    pairs = ledger[ledger.status == "paired"]
    n = len(pairs)
    result = dict(provider=provider, **SPEC, mode="retrospective", horizon_hours=6,
                  delay_slots=5, cutoff_before_issue_minutes=5,
                  available_by_utc=now.isoformat(), import_sha256=sha256(raw).hexdigest(),
                  replay_sha256=sha256(replay).hexdigest(), scheduled=len(grid), paired=n,
                  coverage=n/len(grid), missing=int(ledger.status.eq("missing").sum()),
                  late_only=int(ledger.status.eq("late_only").sum()),
                  versions_outside_grid=len(versions)-len(relevant),
                  late_versions=len(relevant)-len(timely), superseded_versions=len(timely)-n,
                  status="complete" if n == len(grid) else "partial" if n else "no_pairs",
                  metrics=None)
    if n:
        local = pairs.p50 - pairs.actual_mw
        other = pairs.forecast_mw - pairs.actual_mw
        delta = local.abs() - other.abs()
        m = dict(v5_mae_mw=float(local.abs().mean()), provider_mae_mw=float(other.abs().mean()),
                 v5_bias_mw=float(local.mean()), provider_bias_mw=float(other.mean()),
                 v5_minus_provider_mae_mw=float(delta.mean()),
                 provider_median_lead_minutes=float((pairs[TARGET]-pairs[ISSUED]).median()
                                                    / pd.Timedelta(minutes=1)),
                 paired_95_mw=None)
        if n == len(grid):
            m["paired_95_mw"] = list(map(float, block_bounds(pairs[TARGET], delta)))
        result["metrics"] = m
    return result, ledger


def run(source: Path, provider: str, output: Path):
    root = PATHS.interim.resolve()
    if not output.resolve().is_relative_to(root) or output.resolve() == root:
        raise ValueError("Output must be a fresh directory under data/interim/")
    summary, ledger = evaluate(source.read_bytes(), provider)
    output.mkdir(parents=True, exist_ok=False)
    ledger.to_csv(output/"targets.csv.gz", index=False, lineterminator="\n",
                  compression={"method":"gzip", "mtime":0})
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output/"summary.json").write_text(report+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    run(options.source, options.provider, options.output)
