"""No look-ahead: current-interval estimates from prior EMI and optional grid features."""
import json

import numpy as np
import pandas as pd

from src.ingestion.vintages import as_of, utc
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import HISTORY, digest
from src.shadow import input_digest
from src.v5 import profile, service
from src.v6 import grid_model, long_gap, now_score, nowcast, transpower


def _features(row, issue, finish):
    current = row["nowcast"]
    observed, received = utc(row["observed_utc"]), utc(row["received_utc"])
    lag = received-observed
    if (not observed <= received <= finish < issue or lag > transpower.AGE_LIMIT
            or received < issue-pd.Timedelta(minutes=5)):
        raise ValueError("bad_sensor_timing")
    target = (issue-SLOT).tz_convert(ZONE)
    angle = (2*target.hour+target.minute//30)*np.pi/24
    # Columns 0..4 are shared; the prior at index 4 is the residual reference.
    values = [np.sin(angle), np.cos(angle), target.weekday() >= 5,
              current["tail_slots"], current["prior_mw"],
              *(row[k] for k in grid_model.GRID), (issue-observed).total_seconds()/60]
    if (not np.isfinite(values).all() or values[4] < 0
            or not 1 <= values[3] <= long_gap.HIGH
            or utc(current["target_start_utc"]) != issue-SLOT):
        raise ValueError("invalid_current_features")
    return values


def _fit(db, prior, row, cutoff):
    current = row["nowcast"]
    features = np.array(_features(row, utc(row["issue_utc"]), cutoff))
    cases = {}
    for item in prior:
        stored = item.get("nowcast", {})
        if (stored.get("model_id") != nowcast.MODEL_ID or stored.get("version") != current["version"]
                or stored.get("state") not in ("warming_up", "predicted")):
            continue
        issue = grid_model._issue(item["issue_utc"])
        if issue+service.LABEL_AGE > cutoff:
            continue
        if issue in cases:
            raise ValueError("duplicate_current_issue")
        actual = now_score.label(db, issue, cutoff)
        if actual is not None:
            cases[issue] = (issue.value, _features(item, issue, utc(item["finished_utc"])), actual)
    days = len({t.tz_convert(ZONE).date() for t in cases})
    current.update(state="warming_up", train_n=len(cases), train_days=days)
    if len(cases) < grid_model.MIN_PAIRS or days < grid_model.MIN_DAYS:
        return

    ordered = [cases[t] for t in sorted(cases)]
    fingerprint = [nowcast.MODEL_ID, current["version"], grid_model.ALPHA, ordered]
    raw = json.dumps(fingerprint, separators=(",", ":"), allow_nan=False).encode()
    x = np.array([entry[1] for entry in ordered])
    residual = np.array([entry[2] for entry in ordered])-x[:, 4]
    current.update(state="predicted", fit_sha256=digest(raw),
                   control_mw=grid_model._ridge(x[:, :5], residual, features[:5]),
                   augmented_mw=grid_model._ridge(x, residual, features))


def estimate(db, prior, item):
    """Called after grid receipt, while the current half-hour is still open."""
    cutoff, issue = utc(item["received_utc"]), grid_model._issue(item["issue_utc"])
    if not issue-pd.Timedelta(minutes=5) <= cutoff < issue:
        raise ValueError("outside_current_window")
    loads = profile.request_window(as_of(db, cutoff), cutoff)
    info = profile.clock_info(loads, cutoff)
    d = info["tail_slots"]
    if d > long_gap.HIGH or info["interior_gaps"] > 6:
        return dict(state="unavailable", reason="unsupported_history")
    # H=0 at an origin one interval earlier. A leading empty slot only satisfies
    # the generic profile history guard. No feature reads it (earliest index 1).
    padded = loads.reindex(pd.date_range(end=issue-SLOT, periods=HISTORY+1, freq=SLOT))
    x, anchor = nowcast.design(padded, HISTORY+1, d)
    version, model = nowcast.load()
    current = dict(model_id=nowcast.MODEL_ID, version=version, target_start_utc=(issue-SLOT).isoformat(),
                   input_sha256=input_digest(loads, cutoff), tail_slots=d, last_end_utc=info["last_end_utc"],
                   prior_mw=float(nowcast.predict(model, x, anchor)[0]), seasonal_mw=float(x[0, 4]))
    _fit(db, prior, dict(item, nowcast=current), cutoff)
    if current["state"] == "predicted" and "version" in item:
        if (item["version"] != long_gap.load()[0] or item["tail_slots"] != d
                or utc(item["target_start_utc"]) != issue+long_gap.LEAD*SLOT):
            raise ValueError("incompatible_long_gap_match")
        for key in ("control", "augmented"):
            current[key+"_6h_mw"] = float(nowcast.adjust(
                model, d, current["prior_mw"], current[key+"_mw"], item["p50"]))
    return current
