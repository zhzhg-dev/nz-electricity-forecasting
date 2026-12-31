"""Offline UNI +6 h quantiles at a 12 h observation gap, with monthly expanding fits."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE, boundary

PARAMS = dict(loss_function="MultiQuantile:alpha=0.05,0.5,0.95", depth=5,
              iterations=100, learning_rate=.08, l2_leaf_reg=5, random_seed=7103,
              thread_count=2, task_type="CPU", verbose=False, allow_writing_files=False)
MONTHS = pd.date_range("2026-01-01", "2026-12-01", tz=ZONE, freq="MS").tz_convert("UTC")
END_LAG = 13*SLOT  # Target starts at +6 h and occupies the following half-hour.
LOCK = pd.Timedelta(days=7)
MARGIN = pd.Timedelta(minutes=5)


def _fit_predict(x_train, residual, x_test):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(**PARAMS).fit(x_train, residual)
    return model.predict(x_test, thread_count=PARAMS["thread_count"])


def predict(issues, features, truth, base):
    """Predict residual quantiles on the Jan–Nov 2026 issue panel.

    Inputs must already use only issue-visible weather and masked demand. The base
    is the raw tree point, not a later calibrated median. No labels enter features.
    """
    if (not isinstance(issues, pd.DatetimeIndex) or str(issues.tz) != "UTC"
            or issues.empty or issues.hasnans or not issues.is_monotonic_increasing
            or not issues.is_unique or not issues.equals(issues.floor(SLOT))
            or issues[0] < boundary("2025-10-10") or issues[-1]+END_LAG > MONTHS[-1]):
        raise ValueError("Expected ordered UTC half-hour issues within the study window")
    if (not isinstance(features, pd.DataFrame) or features.empty
            or not features.columns.is_unique
            or not (features.index.equals(issues) or features.index.equals(pd.RangeIndex(len(issues))))):
        raise ValueError("Misaligned feature panel")
    x = features.to_numpy(dtype=float)
    y, center = np.asarray(truth, dtype=float), np.asarray(base, dtype=float)
    if (y.shape != (len(issues),) or center.shape != y.shape or (y < 0).any()
            or not all(np.isfinite(a).all() for a in (x, y, center))):
        raise ValueError("Expected finite aligned features, base and demand")

    # The warm-up can contain skipped examples; the evaluation grid cannot shrink.
    index = issues[issues >= MONTHS[0]]
    if not index.equals(pd.date_range(MONTHS[0], MONTHS[-1]-END_LAG, freq=SLOT)):
        raise ValueError("Incomplete scored half-hours")
    target_ends = issues+END_LAG
    forecasts, folds = [], []
    for first, end in zip(MONTHS[:-1], MONTHS[1:], strict=True):
        cutoff = first-MARGIN
        train = target_ends+LOCK <= cutoff
        test = (issues >= first) & (issues < end)
        if train.sum() < 2:
            raise ValueError("Insufficient locked training labels")
        residuals = _fit_predict(x[train], y[train]-center[train], x[test])
        if residuals.shape != (test.sum(), 3) or not np.isfinite(residuals).all():
            raise ValueError("Invalid MultiQuantile output")
        crossed = (np.diff(residuals, axis=1) < 0).any(axis=1)
        # Rearrange each triplet independently, without looking at any outcome.
        forecasts.append(np.maximum(0., center[test, None]+np.sort(residuals, axis=1)))
        folds.append(dict(cutoff_utc=cutoff.isoformat(), train_n=int(train.sum()),
                          last_target_end_utc=target_ends[train].max().isoformat(),
                          scored_n=int(test.sum()), crossings=int(crossed.sum())))
    result = pd.DataFrame(np.vstack(forecasts), index=index, columns=["p05", "p50", "p95"])
    result.attrs.update(folds=folds, crossings=sum(f["crossings"] for f in folds))
    return result
