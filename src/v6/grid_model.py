"""Prequential residual comparison for the private grid-sensor shadow only."""
import json

import numpy as np

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.models.registry import digest
from src.v6 import long_gap, transpower
from src.v6.gap_shadow import LOCK

MODEL_ID = "uni-6h-grid-ridge-v1"
ALPHA = 24.0
MIN_PAIRS, MIN_DAYS = 96, 7
GRID = ("gz1_mean_mw", "gz1_delta_mw", "gz2_mean_mw", "gz2_delta_mw")
LEAD = long_gap.LEAD*SLOT


def _issue(value):
    issue = utc(value)
    if issue != issue.floor(SLOT):
        raise ValueError("unaligned_grid_issue")
    return issue


def label(db, issue, stamp):
    """The last revision at the original D+7 lock, including explicit retractions."""
    issue = _issue(issue)
    lock = issue+LOCK
    if utc(stamp) < lock:
        return None
    target = issue+LEAD
    row = db.execute("SELECT mw FROM events WHERE slot=? AND seen BETWEEN ? AND ? "
                     "ORDER BY seen DESC LIMIT 1",
                     (target.value, (target+SLOT).value, lock.value)).fetchone()
    if row is None or row[0] is None:
        return None
    mw = float(row[0])
    if not np.isfinite(mw) or mw < 0:
        raise ValueError("invalid_grid_label")
    return mw


def _features(row, issue, finished):
    from src.v6.trial import MARGIN

    observed, received = utc(row["observed_utc"]), utc(row["received_utc"])
    if (not observed <= received <= finished < issue or received < issue-MARGIN
            or received-observed > transpower.AGE_LIMIT):
        raise ValueError("invalid_grid_timing")
    # Weekend is a property of the target half-hour, not its UTC issue day.
    target = (issue+LEAD).tz_convert(ZONE)
    angle = (2*target.hour+target.minute//30)*np.pi/24
    tail = row["tail_slots"]
    if not isinstance(tail, (int, np.integer)) or not long_gap.LOW <= tail <= long_gap.HIGH:
        raise ValueError("invalid_grid_tail")
    x = np.array([np.sin(angle), np.cos(angle), target.weekday() >= 5, tail, row["p50"],
                  *(row[k] for k in GRID)], dtype=float)
    if not np.isfinite(x).all() or x[4] < 0:
        raise ValueError("invalid_grid_features")
    return x


def _ridge(train, residual, current):
    """Fit an unpenalized intercept; the current observation never enters scaling."""
    center, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-12] = 1.
    x = (train-center)/scale
    intercept = residual.mean()
    slopes = np.linalg.solve(x.T@x + ALPHA*np.eye(x.shape[1]), x.T@(residual-intercept))
    adjustment = intercept+((current-center)/scale)@slopes
    predicted = float(current[4]+adjustment)
    if not np.isfinite(predicted):
        raise ValueError("invalid_grid_prediction")
    return max(0., predicted)


def fit_pair(db, prior, current, cutoff):
    """Compare the same mature matched rows, adding only the four sensor features."""
    cutoff = utc(cutoff)
    issue, version = _issue(current["issue_utc"]), current["version"]
    if not isinstance(version, str) or not version.strip():
        raise ValueError("missing_long_gap_version")
    features = _features(current, issue, cutoff)
    rows = {}
    for row in prior:
        if (row.get("version") != version or row.get("model_id", MODEL_ID) != MODEL_ID
                or row.get("state") == "fit_failed"):
            continue
        t = _issue(row["issue_utc"])
        if t+LOCK > cutoff:
            continue
        if t in rows:
            raise ValueError("duplicate_grid_issue")
        finished = utc(row["finished_utc"])
        x = _features(row, t, finished)
        actual = label(db, t, cutoff)
        if actual is not None:
            rows[t] = (t.value, utc(row["observed_utc"]).value, utc(row["received_utc"]).value,
                       finished.value, x.tolist(), actual)
    days = len({t.tz_convert(ZONE).date() for t in rows})
    out = dict(model_id=MODEL_ID, state="warming_up", train_n=len(rows), train_days=days)
    if len(rows) < MIN_PAIRS or days < MIN_DAYS:
        return out

    # Hash the same ordered numerical inputs that feed both fits. Do not include
    # current values, immature cases or unused revisions in the fit identity.
    matched = [rows[t] for t in sorted(rows)]
    raw = json.dumps([MODEL_ID, ALPHA, version, matched], separators=(",", ":"), allow_nan=False)
    matrix = np.array([r[-2] for r in matched])
    residual = np.array([r[-1] for r in matched])-matrix[:, 4]
    out.update(state="predicted", fit_sha256=digest(raw.encode()),
               control_mw=_ridge(matrix[:, :-len(GRID)], residual, features[:-len(GRID)]),
               augmented_mw=_ridge(matrix, residual, features))
    return out
