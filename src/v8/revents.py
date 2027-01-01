"""H4: freeze one-to-one warning matches before slicing by NZ target date."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT

HIGH_MW = 1836.


def mark(frame, model, threshold):
    """Return slot-level flags. Missing truth does not interrupt forecast history.

    Only the supplied previous_mw denotes the prior *real* target. An issue
    calendar gap breaks the prior *forecast* state and loose-match window.
    Times on a match belong to its event start, not to the alert row.
    """
    issue = frame.index
    target = pd.DatetimeIndex(frame.target_utc)
    if (not isinstance(issue, pd.DatetimeIndex) or str(issue.tz) != "UTC"
            or issue.hasnans or not issue.is_unique or not issue.is_monotonic_increasing
            or not issue.equals(issue.floor(SLOT)) or not target.equals(issue+12*SLOT)):
        raise ValueError("expected ordered unique half-hour UTC issues and +6 h targets")
    p = frame[model].to_numpy(dtype=float, na_value=np.nan)
    if not 0 <= threshold <= 1 or ((p < 0) | (p > 1)).any():
        raise ValueError("invalid probability or alert threshold")
    y = frame.actual_mw.to_numpy(dtype=float, na_value=np.nan)
    previous = frame.previous_mw.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(y).any() or np.isinf(previous).any() or (y < 0).any() or (previous < 0).any():
        raise ValueError("expected nonnegative MW or missing values")

    high = y >= HIGH_MW
    start = high & (previous < HIGH_MW)
    alert = p >= threshold
    prior_known = np.zeros(len(issue), dtype=bool)
    prior_known[1:] = (issue[1:]-issue[:-1] == SLOT) & np.isfinite(p[:-1])
    fresh = alert & prior_known & ~np.roll(alert, 1)

    # Oldest start first; prefer its nearest unused transition (including now).
    unused = fresh.copy()
    lead = np.full(len(issue), np.nan)
    offset = np.full(len(issue), np.nan)
    for i in np.flatnonzero(start):
        for j in range(i, max(i-3, -1), -1):
            if target[i]-target[j] != (i-j)*SLOT:
                break
            if unused[j]:
                unused[j] = False
                lead[i] = (target[i]-issue[j])/pd.Timedelta(hours=1)
                offset[i] = (target[j]-target[i])/pd.Timedelta(minutes=1)
                break

    return pd.DataFrame(dict(
        high=high, start=start, alert=alert, new_alert=fresh, caught=start & alert,
        exact=start & fresh, loose=np.isfinite(lead), false=alert & ~high & np.isfinite(y),
        missed=high & ~alert & np.isfinite(p), unknown_start=high & ~np.isfinite(previous),
        unknown_alert=alert & ~prior_known, lead_hours=lead, offset_minutes=offset,
    ), index=issue)


def summary(marked, mask):
    """Counts on scored slots only, retaining matches to earlier periods."""
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (len(marked),):
        raise ValueError("expected one positional boolean per issue")
    selected = marked.loc[mask]
    counts = {name: int(selected[name].sum()) for name in (
        "caught", "exact", "loose", "false", "missed", "unknown_start", "unknown_alert")}
    return dict(starts=int(selected.start.sum()), **counts,
                loss_4to1=counts["false"]+4*counts["missed"],
                mean_lead_hours=float(selected.lead_hours.mean()),
                mean_offset_minutes=float(selected.offset_minutes.mean()))
