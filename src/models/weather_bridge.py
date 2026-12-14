"""Retrospective fixed 50:50 weather cross-check against the frozen forward blend."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import boundary
from src.models.forward import DATES, block_bounds


def matched(forward: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    key = ["issue_utc", "horizon_hours"]
    v3 = forward[forward.horizon_hours.isin([6, 24])]
    weather = annual[annual.lag_hours == 8].rename(columns={"target_utc": "target_start_utc"})
    if v3.duplicated(key).any() or weather.duplicated(key).any():
        raise ValueError("Duplicate issue / horizon")
    join_on = key + ["target_start_utc", "actual_mw"]
    out = v3.merge(weather, how="inner", on=join_on, validate="one_to_one")
    values = out[["actual_mw", "blend_mw", "no_weather_mw", "auckland_mw"]]
    if out.empty or len(out) != len(v3) or not np.isfinite(values).all().all():
        raise ValueError("Require exact target and actual agreement on every forward forecast")
    return out


def bridge() -> pd.DataFrame:
    forward = pd.read_csv(PATHS.processed / "forward_predictions.csv.gz",
                          usecols=["issue_utc", "target_start_utc", "horizon_hours", "actual_mw", "split", "blend_mw"],
                          parse_dates=["issue_utc", "target_start_utc"])
    annual = pd.read_csv(PATHS.reports / "annual_weather_predictions.csv.gz",
                         usecols=["issue_utc", "target_utc", "horizon_hours", "actual_mw", "lag_hours",
                                  "no_weather_mw", "auckland_mw"],
                         parse_dates=["issue_utc", "target_utc"])
    frame = matched(forward, annual)
    windows = {split: frame.split == split for split in DATES}
    windows["Winter 2026"] = frame.target_start_utc.between(
        boundary("2026-06-01"), boundary("2026-09-01"), inclusive="left")
    records = []
    for split, mask in windows.items():
        for horizon in (6, 24):
            part = frame[mask & (frame.horizon_hours == horizon)]
            if part.empty:
                raise ValueError(f"Empty comparison: {split} / {horizon} h")
            v3 = part.blend_mw
            errors = {
                "v3": (v3 - part.actual_mw).abs(),
                "v3_no_weather": ((v3 + part.no_weather_mw) / 2 - part.actual_mw).abs(),
                "v3_auckland": ((v3 + part.auckland_mw) / 2 - part.actual_mw).abs(),
            }
            record = {"split": split, "horizon_hours": horizon, "n": len(part)}
            record.update({name + "_mae_mw": err.mean() for name, err in errors.items()})
            for ref in ("v3_no_weather", "v3"):
                delta = errors["v3_auckland"] - errors[ref]
                low, high = block_bounds(part.target_start_utc, delta)
                prefix = "delta_vs_" + ref
                record.update({prefix + "_mw": delta.mean(),
                               prefix + "_p025_mw": low, prefix + "_p975_mw": high})
            records.append(record)
    return pd.DataFrame(records)


if __name__ == "__main__":
    bridge().to_csv(PATHS.reports / "weather_bridge.csv", index=False, lineterminator="\n")
