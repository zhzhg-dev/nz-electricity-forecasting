"""Rebuild and audit the paired Chronos-2 table without torch or model weights."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.annual_weather import ARCHIVE, SNAPSHOTS
from src.models.demand_v2 import SLOT, ZONE, interval_metrics
from src.models.forward import SOURCES, block_bounds, history
from src.models.v4_chronos import (EXPERIMENTS, METADATA, OUTPUTS, PREDICTIONS, QUANTILES,
                                   REFERENCE, reference)
from src.models.v4_chronos_weights import FILES, MODEL, REVISION, sha256

SUMMARY = PATHS.reports / "v4_chronos.csv"
DESIGN = ["variant", "context_days", "delay_slots"]
KEYS = ["issue_utc", "target_start_utc", "horizon_hours"]
HIGH_LOAD = 1836.


def lag_ramp(demand: pd.Series, base: pd.DataFrame, delay: int) -> np.ndarray:
    """Same three-week re-anchored ramp as the service-payload lag study."""
    origin = pd.DatetimeIndex(base.issue_utc) - (delay + 1) * SLOT
    target = pd.DatetimeIndex(base.target_start_utc)
    changes = []
    for week in (1, 2, 3):
        offset = pd.Timedelta(weeks=week)
        changes.append(demand.loc[target - offset].to_numpy() - demand.loc[origin - offset].to_numpy())
    return demand.loc[origin].to_numpy() + np.mean(changes, axis=0)


def validated() -> pd.DataFrame:
    manifest = json.loads(METADATA.read_text(encoding="utf-8"))
    files = [PREDICTIONS, REFERENCE, ARCHIVE, *(SNAPSHOTS / f"{name}.csv.gz" for name in SOURCES)]
    if (manifest["model"] != MODEL or manifest["revision"] != REVISION
            or manifest["weights_sha256"] != FILES
            or manifest["quantiles"] != dict(zip(OUTPUTS, QUANTILES))
            or manifest["sha256"] != {f.name: sha256(f) for f in files}):
        raise ValueError("Chronos run manifest does not match replay inputs or output")

    demand = history(SNAPSHOTS)
    base = reference(demand)
    frame = pd.read_csv(PREDICTIONS, parse_dates=KEYS[:2])
    groups = frame.groupby(DESIGN)
    if len(frame) != len(base) * len(EXPERIMENTS) or set(groups.groups) != set(EXPERIMENTS):
        raise ValueError("Missing or unexpected Chronos experiments")
    if not np.isfinite(frame[OUTPUTS]).all().all() or (np.diff(frame[OUTPUTS], axis=1) < 0).any():
        raise ValueError("Invalid or crossing quantiles")

    for (_, _, delay), part in groups:
        pd.testing.assert_frame_equal(part[KEYS].reset_index(drop=True), base[KEYS])
        np.testing.assert_allclose(part.actual_mw, base.actual_mw, atol=1e-6, rtol=0)
        policy = base.seasonal_mw if delay else base.blend_mw
        np.testing.assert_allclose(part.policy_mw, policy, atol=1e-6, rtol=0)
        frame.loc[part.index, "lag_ramp_mw"] = lag_ramp(demand, base, delay)
    return frame


def wis(y: np.ndarray, predictions: np.ndarray) -> float:
    """Seven equally weighted pinball losses × 2 = 50/80/90% weighted interval score."""
    residual = y[:, None] - predictions
    return float(2 * np.mean(residual * (np.array(QUANTILES) - (residual < 0))))


def metrics(frame: pd.DataFrame) -> dict:
    actual = frame.actual_mw.to_numpy()
    high = actual >= HIGH_LOAD
    error = (frame.chronos_mw - actual).abs()
    policy = (frame.policy_mw - actual).abs()
    delta = error - policy
    lower, upper = block_bounds(frame.target_start_utc, delta)
    interval = interval_metrics(actual, frame.lower_mw.to_numpy(), frame.upper_mw.to_numpy())
    return {
        "n": len(frame), "chronos_mae_mw": error.mean(), "policy_mae_mw": policy.mean(),
        "lag_ramp_mae_mw": (frame.lag_ramp_mw - actual).abs().mean(),
        "delta_mae_mw": delta.mean(), "delta_low_mw": lower, "delta_high_mw": upper,
        "high_n": int(high.sum()), "high_chronos_mae_mw": error[high].mean(),
        "high_policy_mae_mw": policy[high].mean(), "coverage_90": interval["coverage"],
        "width_90_mw": interval["mean_width_mw"], "interval_score_90_mw": interval["interval_score"],
        "wis_mw": wis(actual, frame[OUTPUTS].to_numpy()),
    }


def score(frame: pd.DataFrame) -> pd.DataFrame:
    month = frame.target_start_utc.dt.tz_convert(ZONE).dt.month
    panels = {"jan_nov": month <= 11, "jan_oct": month < 11, "nov": month == 11,
              "winter": month.isin([6, 7, 8])}
    keys = DESIGN + ["horizon_hours"]
    rows = []
    for panel, mask in panels.items():
        for key, part in frame[mask].groupby(keys):
            rows.append({"panel": panel, **dict(zip(keys, key)), **metrics(part)})
    return pd.DataFrame(rows)


def verify():
    pd.testing.assert_frame_equal(pd.read_csv(SUMMARY), score(validated()), atol=1e-7, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate scores after inference.")
    if parser.parse_args().write:
        score(validated()).to_csv(SUMMARY, index=False, float_format="%.8f", lineterminator="\n")
    else:
        verify()
        print("Chronos-2: all forecast keys, policy values, input digests and scores verified.")
