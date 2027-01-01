"""Causal peak-onset notifications and a fixed-grid calibration search."""
import numpy as np
import pandas as pd

SLOT = pd.Timedelta(minutes=30)
OFF = 1.001  # finite, CSV-safe no-notification policy


def _values(values, issues, name):
    if (isinstance(values, pd.Series) and isinstance(values.index, pd.DatetimeIndex)
            and not values.index.equals(issues)):
        raise ValueError(f"misaligned {name} timestamps")
    x = np.asarray(values, dtype=float)
    if x.shape != (len(issues),):
        raise ValueError(f"expected one {name} value per issue")
    return x


def _inputs(issues, scores):
    issues = pd.DatetimeIndex(issues)
    if (str(issues.tz) != "UTC" or issues.hasnans or not issues.is_unique
            or not issues.is_monotonic_increasing or not issues.equals(issues.floor(SLOT))):
        raise ValueError("expected unique ordered UTC half-hour issues")
    x = _values(scores, issues, "score")
    if ((x < 0) | (x > 1)).any():
        raise ValueError("expected probabilities or NaN")
    contiguous = np.zeros(len(issues), dtype=bool)
    contiguous[1:] = issues[1:]-issues[:-1] == SLOT
    return issues, x, contiguous


def _stream(scores, contiguous, thresholds):
    """One state per threshold, updated in issue order without consulting labels."""
    previous = False
    for score, adjacent in zip(scores, contiguous):
        sent = np.greater_equal(score, thresholds)  # NaN never triggers
        if adjacent:
            sent &= ~previous
        previous = sent
        yield sent


def pulses(issues, scores, threshold):
    """Send on the first, third, fifth, ... consecutive qualifying slots."""
    if not np.isscalar(threshold) or not 0 <= threshold <= OFF:
        raise ValueError("invalid threshold")
    issues, scores, contiguous = _inputs(issues, scores)
    return np.fromiter(_stream(scores, contiguous, threshold), dtype=bool, count=len(issues))


def choose(issues, scores, labels, budget):
    """Tune on caller-supplied calibration issues only. Budget counts false alerts.

    Cooldown makes counts nonmonotonic in threshold. Replay the entire fixed
    grid in parallel, including unlabelled slots, but count only known outcomes.
    """
    if not np.isscalar(budget) or not np.isfinite(budget) or budget < 0:
        raise ValueError("expected a finite nonnegative false-alert budget")
    issues, scores, contiguous = _inputs(issues, scores)
    y = _values(labels, issues, "label")
    if not (np.isnan(y) | (y == 0) | (y == 1)).all():
        raise ValueError("expected binary labels or NaN")

    grid = np.append(np.arange(1, 1001)/1000, OFF)
    tp = np.zeros(len(grid), dtype=np.int64)
    fp = np.zeros_like(tp)
    for sent, label in zip(_stream(scores, contiguous, grid), y):
        if label == 1:
            tp += sent
        elif label == 0:
            fp += sent
    eligible = fp <= budget
    best = max(np.flatnonzero(eligible), key=lambda i: (tp[i], -fp[i], grid[i]))
    sweep = pd.DataFrame(dict(threshold=grid, tp=tp, fp=fp, eligible=eligible))
    return float(grid[best]), sweep
