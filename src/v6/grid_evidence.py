"""Read-only, same-window comparisons for the private UNI sensor trial."""
from collections import Counter, defaultdict
from math import fsum, isfinite

from src.ingestion.vintages import utc
from src.models.demand_v2 import ZONE
from src.v6 import grid_model, grid_readiness

# The same five point predictions, target and label clock in every row.
POINTS = ("original", "direct_control", "direct_sensor", "transfer_control", "transfer_sensor")
CONTRASTS = {
    "direct_increment": ("direct_sensor", "direct_control"),
    "transfer_increment": ("transfer_sensor", "transfer_control"),
    "transfer_vs_direct": ("transfer_sensor", "direct_sensor"),
}


def _mean(values):
    return fsum(values)/len(values)


def _contrast(by_date):
    """Slot and date weights answer different questions; neither is a significance test."""
    means = [_mean(day) for day in by_date.values()]
    result = dict(equal_date_delta_mw=_mean(means),
                  lower_dates=sum(v < 0 for v in means), higher_dates=sum(v > 0 for v in means),
                  tied_dates=sum(v == 0 for v in means))
    if len(means) > 1:
        # Remove an entire issue date, retaining slot weights on the other dates.
        n = sum(map(len, by_date.values()))
        total = fsum(map(fsum, by_date.values()))
        changes = [(total-fsum(day))/(n-len(day)) for day in by_date.values()]
        result.update(omit_date_min_mw=min(changes), omit_date_max_mw=max(changes))
    return result


def _scores(pairs):
    if not pairs:
        return dict(paired=0, dates=0)
    mae = {name: _mean([errors[name] for _, errors in pairs]) for name in POINTS}
    contrasts = {}
    for name, (left, right) in CONTRASTS.items():
        groups = defaultdict(list)
        for date, errors in pairs:
            groups[date].append(errors[left]-errors[right])
        contrasts[name] = dict(delta_mw=mae[left]-mae[right], **_contrast(groups))
    return dict(paired=len(pairs), dates=len({date for date, _ in pairs}),
                mae_mw=mae, contrasts=contrasts)

def _exclude(row):
    if row["state"] == "source_failed":
        return "source_failed"
    if row["state"] == "unmatched":
        return "no_long_gap"
    if row["state"] == "fit_failed":
        return "direct_failed"
    current = row.get("nowcast")
    if not current or current["state"] == "unavailable":
        return "no_current"
    if row["state"] != "predicted" or current["state"] != "predicted":
        return "warming_up"
    return None


def _points(row):
    current = row["nowcast"]
    if current["tail_slots"] != row["tail_slots"]:
        raise ValueError("inconsistent_sensor_gap")
    for arm in (row, current):
        if (arm["train_n"] < grid_model.MIN_PAIRS or arm["train_days"] < grid_model.MIN_DAYS
                or not arm["fit_sha256"]):
            raise ValueError("unverified_sensor_fit")
    points = (row["p50"], row["control_mw"], row["augmented_mw"],
              current["control_6h_mw"], current["augmented_6h_mw"])
    if any(not isfinite(v) or v < 0 for v in points):
        raise ValueError("invalid_sensor_prediction")
    return dict(zip(POINTS, points, strict=True))


def summarize(db, rows, stamp):
    """No refitting, imputation or pooling across versions. Caller verifies the twins."""
    stamp = utc(stamp)
    rows = [row for row in rows if utc(row["finished_utc"]) <= stamp]
    training = grid_readiness.summarize(db, rows, stamp)
    excluded, groups = Counter(), {}
    for row in rows:
        reason = _exclude(row)
        if reason:
            excluded[reason] += 1
            continue
        issue = grid_model._issue(row["issue_utc"])
        item = row["nowcast"]
        key = ":".join([row["model_id"], row["version"], item["model_id"], item["version"]])
        points = _points(row)
        group = groups.setdefault(key, dict(pending=0, missing_label=0, pairs=[]))
        if issue+grid_model.LOCK > stamp:
            group["pending"] += 1
            continue
        label = grid_model.label(db, issue, stamp)
        if label is None:
            group["missing_label"] += 1
            continue
        errors = {name: abs(label-value) for name, value in points.items()}
        group["pairs"].append((issue.tz_convert(ZONE).date(), errors))
    for group in groups.values():
        group.update(_scores(group.pop("pairs")))
    return dict(mode="shadow_only", trial_credit=0, release="hold", as_of_utc=stamp.isoformat(),
                training=training, recorded=len(rows), excluded=dict(sorted(excluded.items())),
                common=len(rows)-sum(excluded.values()), by_version=groups)
