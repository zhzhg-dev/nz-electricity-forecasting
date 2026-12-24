"""Read-only warm-up accounting for the two private grid corrections."""
from collections import defaultdict

from src.ingestion.vintages import utc
from src.models.demand_v2 import ZONE
from src.v5 import service
from src.v6 import grid_model, now_live, now_score, transpower


def _key(item):
    parts = item["model_id"], item["version"]
    if any(not isinstance(s, str) or not s.strip() or ":" in s for s in parts):
        raise ValueError("invalid_training_identity")
    return ":".join(parts)


def _groups(rows, stamp):
    from src.v6.trial import MARGIN

    direct, current = defaultdict(list), defaultdict(list)
    seen = set()
    for row in rows:
        finish = utc(row["finished_utc"])
        if finish > stamp:
            continue
        issue = grid_model._issue(row["issue_utc"])
        if issue in seen:
            raise ValueError("duplicate_grid_issue")
        seen.add(issue)
        if not issue-MARGIN <= finish < issue:
            raise ValueError("invalid_grid_completion")
        if row["state"] == "source_failed":
            continue
        received, observed = utc(row["received_utc"]), utc(row["observed_utc"])
        if not (issue-MARGIN <= received <= finish and observed <= received <= observed+transpower.AGE_LIMIT):
            raise ValueError("invalid_grid_receipt")
        # Validate inputs against the same feature constructors as the two fits.
        # A missing long-gap match does not disqualify a current-interval estimate.
        if row["state"] in ("warming_up", "predicted"):
            if utc(row["target_start_utc"]) != issue+grid_model.LEAD:
                raise ValueError("wrong_grid_target")
            grid_model._features(row, issue, finish)
            direct[_key(row)].append(issue)
        elif row["state"] != "fit_failed" and (row["state"] != "unmatched" or "version" in row):
            raise ValueError("invalid_grid_state")
        item = row.get("nowcast")
        if item is not None and item["state"] != "unavailable":
            if item["state"] not in ("warming_up", "predicted"):
                raise ValueError("invalid_nowcast_state")
            now_live._features(row, issue, finish)
            current[_key(item)].append(issue)
    return direct, current


def _counts(db, issues, stamp, delay, label):
    # This optimistic bound can only use receipts that already exist. A
    # pending label may be absent or retracted by its lock, postponing the fit.
    train_days, possible_days = set(), set()
    trainable = pending = 0
    next_lock = earliest = None
    for issue in sorted(issues):
        lock = issue+delay
        date = issue.tz_convert(ZONE).date()
        if lock > stamp:
            pending += 1
            if next_lock is None:
                next_lock = lock.isoformat()
        elif label(db, issue, stamp) is not None:
            trainable += 1
            train_days.add(date)
        else:
            continue
        possible_days.add(date)
        if (earliest is None and trainable+pending >= grid_model.MIN_PAIRS
                and len(possible_days) >= grid_model.MIN_DAYS):
            earliest = lock.isoformat()

    mature = len(issues)-pending
    return dict(candidates=len(issues), pending=pending, mature=mature, trainable=trainable,
                missing_label=mature-trainable, train_days=len(train_days),
                remaining_pairs=max(0, grid_model.MIN_PAIRS-trainable),
                remaining_days=max(0, grid_model.MIN_DAYS-len(train_days)),
                ready=trainable >= grid_model.MIN_PAIRS and len(train_days) >= grid_model.MIN_DAYS,
                next_lock_utc=next_lock, earliest_ready_utc_from_existing=earliest)


def summarize(db, rows, stamp):
    """Inspect existing completed receipts; never fit a model or look past a label lock."""
    stamp = utc(stamp)
    direct, current = _groups(rows, stamp)
    return dict(
        direct={k: _counts(db, v, stamp, grid_model.LOCK, grid_model.label) for k, v in direct.items()},
        current={k: _counts(db, v, stamp, service.LABEL_AGE, now_score.label) for k, v in current.items()},
    )
