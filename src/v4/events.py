"""Fixed issue-time rules, scored on the same 2026 NZ winter targets in each cell."""
import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import HORIZON_STEPS, SLOT, boundary
from src.models.forward import block_bounds
from src.v4.model import THRESHOLD

OUT = PATHS.reports
START, STOP = boundary("2026-06-01"), boundary("2026-09-01")
TIMES = ["issue_utc", "target_start_utc", "target_end_utc"]
KEYS = ["horizon_hours", "delay_slots"]
COSTS = (1, 4)
RULES = {
    "policy": ("policy_mw", THRESHOLD),
    "v4_median": ("p50", THRESHOLD),
    "risk_50": ("risk", .50),
    "risk_20": ("risk", .20),
}


def load_cases(directory=OUT):
    path = directory / "v4_predictions.csv.gz"
    meta = json.loads((directory / "v4_study.json").read_text(encoding="utf-8"))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["cases_sha256"]:
            raise ValueError("Study prediction digest mismatch")
    if meta["training"]["threshold"] != THRESHOLD:
        raise ValueError("Risk target changed")
    cases = pd.read_csv(path, parse_dates=TIMES,
                        usecols=TIMES + KEYS + ["actual_mw", "policy_mw", "p50", "risk"])
    if len(cases) != meta["rows"]:
        raise ValueError("Unexpected study row count")
    return cases


def cells(frame):
    # Keep one May slot solely to identify transitions at the June boundary.
    grid = pd.date_range(START - SLOT, STOP, inclusive="left", freq=SLOT)
    winter = frame[(frame.target_start_utc >= grid[0]) & (frame.target_start_utc < STOP)]
    expected = set(product((h / 2 for h in HORIZON_STEPS), range(8)))
    grouped = winter.groupby(KEYS, dropna=False)
    if set(grouped.groups) != expected:
        raise ValueError("Expected four leads and eight delays")
    truth = None
    for (lead, delay), part in grouped:
        part = part.sort_values("target_start_utc")
        values = part[["actual_mw", "policy_mw", "p50", "risk"]].to_numpy()
        if (not pd.DatetimeIndex(part.target_start_utc).equals(grid)
                or not pd.DatetimeIndex(part.target_end_utc).equals(grid + SLOT)
                or not pd.DatetimeIndex(part.issue_utc).equals(grid - pd.Timedelta(hours=lead))
                or not np.isfinite(values).all() or (values < 0).any() or (part.risk > 1).any()):
            raise ValueError("Invalid window, issue clock or prediction")
        if truth is None:
            truth = part.actual_mw.to_numpy()
        elif not np.array_equal(part.actual_mw, truth):
            raise ValueError("Unmatched labels across cells")
        yield {"horizon_hours": lead, "delay_slots": delay}, part


def alarms(frame):
    """Independent pointwise decisions. No outcomes, future ranks or realised budgets."""
    return {name: frame[column].to_numpy() >= cutoff
            for name, (column, cutoff) in RULES.items()}


def _ratio(a, b):
    return float(a / b) if b else None


def score_cell(frame):
    decisions = alarms(frame)
    positive = frame.actual_mw.to_numpy() >= THRESHOLD
    high = positive[1:]
    starts = high & ~positive[:-1]
    dates = frame.target_start_utc.iloc[1:]
    for rule, decision in decisions.items():
        alert = decision[1:]
        edges = alert & ~decision[:-1]
        tp = int((alert & high).sum())
        fp = alert & ~high
        fn = ~alert & high
        caught = int((alert & starts).sum())
        row = dict(rule=rule, cutoff=RULES[rule][1], n=len(high), high_n=int(high.sum()),
                   alerts=int(alert.sum()), tp=tp, fp=int(fp.sum()), fn=int(fn.sum()),
                   precision=_ratio(tp, alert.sum()), recall=_ratio(tp, high.sum()),
                   starts=int(starts.sum()), starts_caught=caught,
                   starts_missed=int(starts.sum()) - caught,
                   start_recall=_ratio(caught, starts.sum()), alarm_edges=int(edges.sum()),
                   aligned_edges=int((edges & starts).sum()))
        base = decisions["policy"][1:]
        for r in COSTS:
            reference = (base & ~high) + r * (~base & high)
            loss = fp + r * fn
            row[f"cost_{r}"] = int(loss.sum())
            row[f"ratio_{r}"] = _ratio(loss.sum(), reference.sum())
            # Mean paired change per 1,000 targets. Resample only after scoring.
            lo, hi = block_bounds(dates, (loss - reference) * 1000)
            row[f"delta_{r}_per_1000"] = float((loss - reference).mean() * 1000)
            row[f"delta_{r}_lo"], row[f"delta_{r}_hi"] = lo, hi
        yield row


def reliability(frame):
    risk = frame.risk.to_numpy()[1:]
    actual = frame.actual_mw.to_numpy()[1:] >= THRESHOLD
    for band, keep in (("[0,.20)", risk < .20), ("[.20,.50)", (.20 <= risk) & (risk < .50)),
                       ("[.50,1]", risk >= .50)):
        yield dict(band=band, n=int(keep.sum()), high_n=int(actual[keep].sum()),
                   mean_risk=float(risk[keep].mean()) if keep.any() else None,
                   high_fraction=float(actual[keep].mean()) if keep.any() else None)


def evaluate(frame):
    scores, bands = [], []
    for key, part in cells(frame):
        scores.extend({**key, **record} for record in score_cell(part))
        bands.extend({**key, **record} for record in reliability(part))
    return pd.DataFrame(scores), pd.DataFrame(bands)


if __name__ == "__main__":
    scores, bands = evaluate(load_cases())
    scores.to_csv(OUT / "v4_events.csv", index=False, float_format="%.10g")
    bands.to_csv(OUT / "v4_events_reliability.csv", index=False, float_format="%.10g")
    print(scores.query("horizon_hours == 6 and delay_slots == 5").to_string(index=False))
