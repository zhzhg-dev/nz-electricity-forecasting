"""Post-hoc tolerance analysis. Offsets are from the forecast target, not issue."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE
from src.v8 import qmetrics, rmetrics
from src.v9 import metrics

WINDOWS = (0, 30, 60)


def _match(targets, labels, sent, window):
    """One uninterrupted yearly replay, nearest unused notification first."""
    slots = window // 30
    unused = sent.copy()
    offset = np.full(len(targets), -1, dtype=int)
    for i in np.flatnonzero(labels == 1):
        for j in range(i, max(-1, i-slots-1), -1):
            if targets[i] - targets[j] != (i-j)*SLOT:
                break
            if unused[j]:
                unused[j] = False
                offset[i] = 30*(i-j)
                break

    # A notification can correspond to an onset anywhere from its own target
    # through target + window, inclusive. Never truncate the window to fit.
    unknown = ~np.isfinite(labels)
    ambiguous = 0
    for j in np.flatnonzero(unused):
        end = j + slots
        if (end >= len(labels) or targets[end] - targets[j] != slots*SLOT
                or unknown[j:end+1].any()):
            ambiguous += 1
    hits = offset >= 0
    counts = dict(alerts=int(sent.sum()), unknown_alerts=int((sent & unknown).sum()),
                  matched=int(hits.sum()), at_0=int((offset == 0).sum()),
                  early_30=int((offset == 30).sum()), early_60=int((offset == 60).sum()),
                  unmatched=int(unused.sum()), ambiguous=ambiguous,
                  confirmed_unmatched=int(unused.sum())-ambiguous)
    return hits, counts


def evaluate(frame):
    """Compare each strategy to baseline at the *same* tolerance, by NZ target year.

    All notifications can match, even those whose own target has unknown truth.
    Unknown-labelled targets are excluded only from the paired recall denominator.
    A confirmed unmatched pulse had a fully observed window and no match under
    the specified allocation rule; it may duplicate an already credited pulse.
    """
    labels, _ = metrics._audit(frame)
    targets = pd.DatetimeIndex(frame.target_utc)
    years = targets.tz_convert(ZONE).year
    rows = []
    for year in qmetrics.YEARS:
        mask = years == year
        t, y = targets[mask], labels[mask]
        known = np.isfinite(y)
        starts = (y[known] == 1).astype(int)
        n = int(starts.sum())
        alerts = {m: frame.loc[mask, m + "_alert"].to_numpy(bool) for m in metrics.MODELS}
        for window in WINDOWS:
            matches = {m: _match(t, y, sent, window) for m, sent in alerts.items()}
            ref = matches["baseline"][0][known].astype(int)
            for model, (hits, counts) in matches.items():
                delta = hits[known].astype(int) - ref
                bounds = rmetrics._start_uncertainty(t[known], starts, delta)
                rows.append(dict(
                    year=year, model=model, window_min=window, starts=n, **counts,
                    missed=n-counts["matched"], recall=counts["matched"]/n if n else np.nan,
                    recovered=int((delta == 1).sum()), lost=int((delta == -1).sum()),
                    recall_delta=delta.sum()/n if n else np.nan,
                    **{"recall_" + k: v for k, v in bounds.items()}))
    return pd.DataFrame(rows)
