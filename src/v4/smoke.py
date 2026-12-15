"""Verify the active candidate over HTTP against the local replay ledger."""
import argparse

import numpy as np
import pandas as pd
import requests

from src.config import PATHS
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import history
from src.models.registry import HISTORY
from src.v4.model import FIELDS


def verify(client, url):
    data = history(PATHS.root/"data/snapshots")
    dates = [boundary(d) for d in ("2026-01-03", "2026-04-05", "2026-09-27", "2026-11-15")]
    cols = ["issue_utc", "horizon_hours", "delay_slots", *FIELDS, "risk"]
    saved = pd.read_csv(PATHS.reports/"v4_predictions.csv.gz", usecols=cols, parse_dates=["issue_utc"])
    saved = saved[saved.issue_utc.isin(dates)].set_index(cols[:3], verify_integrity=True)
    version = None
    for t in dates:
        for d in range(8):
            series = data.loc[t-HISTORY*SLOT:t-SLOT].copy()
            if d:
                series.iloc[-d:] = np.nan
            payload = dict(region="UNI", history_start_utc=series.index[0].isoformat(),
                           issue_utc=t.isoformat(),
                           values_mw=[None if pd.isna(v) else v for v in series])
            result = client.post(url+"/v2/forecast", json=payload, timeout=30)
            result.raise_for_status()
            body = result.json()
            version = version or body["version"]
            rows = body["forecasts"]
            if (body["version"] != version or body["mode"] != "shadow_only"
                    or body["delay_minutes"] != d*30
                    or [r["horizon_hours"] for r in rows] != [.5, 1., 6., 24.]):
                raise ValueError("Inconsistent shadow response")
            for row in rows:
                match = saved.loc[(t, row["horizon_hours"], d)]
                np.testing.assert_allclose([row[k] for k in cols[3:]], match, rtol=0, atol=1e-6)
    print("128 matched shadow forecasts including both DST transition days", version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    verify(requests, parser.parse_args().url.rstrip("/"))
