"""Container health probe: contract only, no benchmark or collection."""
import pandas as pd
import requests

from src.models.registry import HISTORY, SLOT, SOURCE, read_series
from src.v4.model import FIELDS


def probe():
    issue = pd.Timestamp("2026-01-01T00:00:00Z")
    grid = pd.date_range(end=issue-SLOT, periods=HISTORY, freq=SLOT)
    # The training source stops at the NZ year boundary. Use a shifted historical
    # fixture for this schema-only request, never as a labeled replay.
    fixture = read_series(SOURCE).iloc[-HISTORY:].tolist()
    body = dict(issue_utc=issue.isoformat(), region="UNI", history_start_utc=grid[0].isoformat(),
                values_mw=[None if pd.isna(v) else v for v in fixture[:-5]] + [None]*5)
    resp = requests.post("http://127.0.0.1:8000/v2/forecast", json=body, timeout=30)
    resp.raise_for_status()
    result = resp.json()
    if result["mode"] != "shadow_only" or result["delay_minutes"] != 150:
        raise ValueError("Not a five-slot shadow forecast")
    if [row["horizon_hours"] for row in result["forecasts"]] != [.5, 1., 6., 24.]:
        raise ValueError("Unexpected leads")
    for row in result["forecasts"]:
        q = [row[k] for k in FIELDS]
        if sorted(q) != q or not 0 <= row["risk"] <= 1:
            raise ValueError("Invalid shadow forecast")


if __name__ == "__main__":
    probe()
