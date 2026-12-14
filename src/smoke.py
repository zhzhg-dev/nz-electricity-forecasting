"""Exercise the HTTP contract and compare every served horizon with the published replay."""
import argparse

import pandas as pd
import requests

from src.config import PATHS
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import history
from src.models.registry import HISTORY


def sample():
    issue = boundary("2026-11-15")
    loads = history(PATHS.root / "data/snapshots").loc[issue - HISTORY * SLOT:issue - SLOT]
    return dict(region="UNI", history_start_utc=loads.index[0].isoformat(),
                issue_utc=issue.isoformat(), values_mw=loads.tolist())


def verify(client, url):
    body = sample()
    response = client.post(url + "/v1/forecast", json=body, timeout=30)
    response.raise_for_status()
    payload = response.json()
    frame = pd.read_csv(PATHS.processed / "forward_predictions.csv.gz", parse_dates=["issue_utc"])
    matched = frame.loc[frame.issue_utc == pd.Timestamp(body["issue_utc"])].set_index("horizon_hours")
    if [p["horizon_hours"] for p in payload["forecasts"]] != [0.5, 1., 6., 24.]:
        raise ValueError("Missing lead")
    for row in payload["forecasts"]:
        saved = matched.loc[row["horizon_hours"]]
        for name in ("baseline_mw", "tree_mw", "blend_mw"):
            if not abs(saved[name] - row[name]) < .001:
                raise ValueError(f"Replay mismatch: {name}: {saved[name]} vs {row[name]}")
    print("All four leads match within 0.001 MW", payload["version"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    verify(requests, parser.parse_args().url.rstrip("/"))
