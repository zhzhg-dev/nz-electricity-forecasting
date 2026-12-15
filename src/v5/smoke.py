"""Exercise the deployed V3 bundle, including the optional neural cross-check."""
import argparse

import pandas as pd
import requests

from src.config import PATHS
from src.smoke import sample


def request_body():
    body = sample()
    cutoff = pd.Timestamp(body["issue_utc"])-pd.Timedelta(minutes=5)
    body.update(cutoff_utc=cutoff.isoformat())
    body["values_mw"][-5:] = [None]*5
    return body


def verify(client, url=""):
    body = request_body()
    response = client.post(url+"/v3/outlook", json=body)
    response.raise_for_status()
    result = response.json()
    if result["status"] != "delayed" or len(result["forecasts"]) != 49:
        raise ValueError("Expected a delayed 24-hour outlook")
    table = pd.read_csv(PATHS.reports/"v5_primary.csv.gz", parse_dates=["issue_utc"])
    saved = table.loc[table.issue_utc == pd.Timestamp(body["issue_utc"])].iloc[0]
    row = result["forecasts"][12]
    for field, reference in (("p05","p05"),("p50","p50"),("p95","p95"),("nhits_mw","nhits")):
        if not abs(row[field]-saved[reference]) < .005:
            raise ValueError(f"Six-hour mismatch: {field}")
    print("Profile and N-HiTS match replay within 0.005 MW",result["version"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    verify(requests,parser.parse_args().url.rstrip("/"))
