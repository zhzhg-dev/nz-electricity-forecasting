"""Offline one-hour nodal replay: expanding refits, known-on-issue levels and capped alerts."""
from __future__ import annotations

import hashlib
import json
from collections import deque
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.ingestion.nodal_study import (
    LAG_MINUTES, MANIFEST, NODES, PRICE_START, SNAPSHOT, STOP, TRAIN_START,
)
from src.ingestion.prss import HALF_HOUR, TZ
from src.models.prss_benchmark import HORIZON, PRICE_MATURITY, local_midnight

WARMUP = date(2025, 11, 1)
TEST = date(2025, 12, 1)
METHODS = ("official_prss", "prss_margin", "logistic", "hist_gradient_boosting")
FEATURES = [
    "prss", "revision", "age_minutes", "vintage_count", "sin_hour", "cos_hour",
    "weekend", "level", "prss_margin", "scaled_margin",
]
LOOKBACK = 28 * 48
PRICE_Q = .95
SCORE_Q = .99
CAP = 3
WEEK = pd.Timedelta(days=7)
REPORT = Path("reports/nodal_study.json")
PREDICTIONS = Path("reports/nodal_study_predictions.csv.gz")
UNCERTAINTY = Path("reports/nodal_study_uncertainty.csv")


def load_panel(snapshot: Path = SNAPSHOT, manifest: Path = MANIFEST) -> pd.DataFrame:
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Nodal snapshot checksum mismatch")
    frame = pd.read_csv(snapshot, parse_dates=["target", "issue", "run"])
    if len(frame) != metadata["rows"] or set(frame.node) != set(NODES):
        raise ValueError("Unexpected nodal panel size or nodes")
    if metadata["assumed_release_lag_minutes"] != LAG_MINUTES:
        raise ValueError("Release lag mismatch")
    expected = pd.date_range(local_midnight(PRICE_START), local_midnight(STOP),
                             freq=HALF_HOUR, inclusive="left")
    for _, rows in frame.groupby("node"):
        if not expected.equals(pd.DatetimeIndex(rows.target)):
            raise ValueError("Missing, duplicate or unordered targets")
    if not frame.target.sub(frame.issue).eq(HORIZON).all():
        raise ValueError("Unexpected forecast horizon")
    if (frame.run.notna() != frame.prss.notna()).any() or (
        frame.run + pd.Timedelta(minutes=LAG_MINUTES) > frame.issue
    ).any():
        raise ValueError("Unavailable PRSS vintage")
    return frame


def prepare(node_frame: pd.DataFrame) -> pd.DataFrame:
    """One uninterrupted, UTC-ordered half-hour grid for one node."""
    data = node_frame.reset_index(drop=True).copy()
    if data.node.nunique() != 1 or not data.target.diff().iloc[1:].eq(HALF_HOUR).all():
        raise ValueError("Require one regular node grid before computing rolling features")
    if not data.target.sub(data.issue).eq(HORIZON).all():
        raise ValueError("Unexpected forecast horizon")
    # At time t - 1h, the last eligible settlement started at t - 7d - 90min.
    delay = (PRICE_MATURITY + HALF_HOUR + HORIZON) // HALF_HOUR
    history = data.final.shift(delay).rolling(LOOKBACK, min_periods=LOOKBACK)
    data["level"] = history.quantile(PRICE_Q)
    data["prss_margin"] = data.prss - data.level
    data["scaled_margin"] = data.prss_margin / history.std().clip(lower=1)
    local = data.target.dt.tz_convert(TZ)
    angle = 2 * np.pi * (local.dt.hour + local.dt.minute / 60) / 24
    data["sin_hour"], data["cos_hour"] = np.sin(angle), np.cos(angle)
    data["weekend"] = local.dt.weekday >= 5
    data["labelled"] = data.final.notna() & data.level.notna()
    data["positive"] = data.labelled & data.final.gt(data.level)
    data["eligible"] = data.prss.notna() & data.level.notna()
    data["paired"] = data.eligible & data.labelled
    data["onset"] = data.positive & (data.labelled & ~data.positive).shift(1, fill_value=False)
    data["season"] = (local.dt.month % 12 // 3).map(
        {0: "summer", 1: "autumn", 2: "winter", 3: "spring"}
    )
    return data


def score_month(data: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp) -> dict:
    """Fit only on matured historical labels, then score without reading target labels."""
    first_issue = start - HORIZON
    matured = data.target.add(HALF_HOUR + PRICE_MATURITY).le(first_issue)
    train = data.loc[data.target.ge(local_midnight(TRAIN_START)) & matured & data.paired]
    test = data.loc[data.target.ge(start) & data.target.lt(stop) & data.eligible]
    y = train.positive.astype(int)
    if y.nunique() != 2:
        raise ValueError("Both classes required for expanding fit")
    models = {
        "logistic": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(C=1, max_iter=1000),
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, min_samples_leaf=40, l2_regularization=1,
            early_stopping=False, random_state=42,
        ),
    }
    if len(test):
        data.loc[test.index, "official_prss"] = test.prss
        for name, model in models.items():
            model.fit(train[FEATURES], y)
            data.loc[test.index, name] = model.predict_proba(test[FEATURES])[:, 1]
    return {
        "first_issue": first_issue.isoformat(), "last_train_target": train.target.max().isoformat(),
        "train_n": len(train), "train_positives": int(y.sum()), "scored_n": len(test),
    }


def cap_alerts(issue: pd.Series, score: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Prior-only rolling P99; accept chronologically until the trailing-week cap binds."""
    if not issue.index.equals(score.index) or not issue.diff().iloc[1:].eq(HALF_HOUR).all():
        raise ValueError("Alerting requires aligned, ordered half-hour issue times")
    cutoff = score.shift(1).rolling(LOOKBACK, min_periods=7 * 48).quantile(SCORE_Q)
    accepted = pd.Series(False, index=score.index)
    recent = deque()
    for idx, instant in issue[score.gt(cutoff)].items():
        while recent and recent[0] <= instant - WEEK:
            recent.popleft()
        if len(recent) < CAP:
            recent.append(instant)
            accepted.at[idx] = True
    return cutoff, accepted


def warned_onsets(rows: pd.DataFrame, alert: pd.Series) -> pd.Series:
    """A 60-minute forecast for either of the first two positive slots can precede onset."""
    next_before = rows.issue.shift(-1).lt(rows.target)
    consecutive = rows.target.shift(-1).sub(rows.target).eq(HALF_HOUR)
    next_hit = (alert & rows.positive).shift(-1, fill_value=False)
    return rows.onset & (alert | (next_before & consecutive & next_hit))


def replay_node(node_frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    data = prepare(node_frame)
    months = pd.date_range(WARMUP, STOP, freq="MS", tz=TZ).tz_convert("UTC")
    fits = [score_month(data, start, stop) for start, stop in zip(months, months[1:])]
    data = data.loc[data.target.ge(local_midnight(WARMUP))].copy()
    for name in METHODS:
        if not data[name].notna().equals(data.eligible):
            raise ValueError(f"Inconsistent forecast availability: {name}")
        cutoff, alert = cap_alerts(data.issue, data[name])
        data[name + "_cutoff"] = cutoff
        data[name + "_alert"] = alert
        data[name + "_warned"] = warned_onsets(data, alert)
    return data.loc[data.target.ge(local_midnight(TEST))].copy(), fits


def summarize(frame: pd.DataFrame) -> dict:
    """Rank scores on matched rows; retain all issued alerts and all known onsets."""
    paired = frame.loc[frame.paired]
    y = paired.positive.astype(int)
    known = int(frame.onset.sum())
    models = {}
    for name in METHODS:
        alert = frame[name + "_alert"]
        count = int(alert.sum())
        hits = int((alert & frame.positive).sum())
        false = int((alert & frame.labelled & ~frame.positive).sum())
        warned = int(frame[name + "_warned"].sum())
        models[name] = {
            "ap": float(average_precision_score(y, paired[name])) if y.sum() else None,
            "brier": (float(brier_score_loss(y, paired[name]))
                      if name in METHODS[2:] and len(y) else None),
            "alerts": count, "hits": hits, "false_alerts": false,
            "unlabelled_alerts": count - hits - false,
            "precision": hits / (hits + false) if hits + false else None,
            "warned_onsets": warned, "onset_recall": warned / known if known else None,
            "false_per_node_week": false * 336 / len(frame),
        }
    return {
        "grid": len(frame), "labelled": int(frame.labelled.sum()), "paired": len(paired),
        "availability": len(paired) / len(frame), "grid_positives": int(frame.positive.sum()),
        "positives": int(y.sum()), "prevalence": float(y.mean()) if len(y) else None,
        "known_onsets": known, "models": models,
    }


def study(panel: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    parts, refits = [], {}
    with threadpool_limits(limits=1):
        for node in NODES:
            scored, refits[node] = replay_node(panel.loc[panel.node.eq(node)])
            parts.append(scored)
    frame = pd.concat(parts, ignore_index=True)
    result = {
        "protocol": {
            "training_from_nz": str(TRAIN_START), "alert_warmup_nz": str(WARMUP),
            "test_start_nz": str(TEST), "test_stop_exclusive_nz": str(STOP),
            "maturity_days_from_period_end": PRICE_MATURITY.days,
            "assumed_release_lag_minutes": LAG_MINUTES,
            "horizon_minutes_to_period_start": int(HORIZON.total_seconds() / 60),
            "history_days": LOOKBACK // 48, "price_quantile": PRICE_Q, "score_quantile": SCORE_Q,
            "alerts_per_rolling_week_per_node_method": CAP,
        },
        "overall": summarize(frame),
        "by_node": {node: summarize(f) for node, f in frame.groupby("node")},
        "by_season": {season: summarize(f) for season, f in frame.groupby("season")},
        "by_node_season": {
            node: {season: summarize(g) for season, g in f.groupby("season")}
            for node, f in frame.groupby("node")
        },
        "refits": refits,
    }
    return result, frame


def day_weights(days: int, draws: int, block: int, seed: int) -> np.ndarray:
    """Joint circular block resamples. First row is the observed (unit-weight) sample."""
    if days < block or min(block, draws) < 1:
        raise ValueError("Invalid day or block count")
    rng = np.random.default_rng(seed)
    starts = rng.integers(days, size=(draws, (days + block - 1) // block, 1))
    sampled = ((starts + np.arange(block)) % days).reshape(draws, -1)[:, :days]
    return np.vstack([np.ones(days), *[np.bincount(s, minlength=days) for s in sampled]])


def bootstrap_ap(scores, y, day, weights):
    """Average precision with repeated days; sort once, aggregate exact ties as one threshold."""
    _, groups = np.unique(-scores, return_inverse=True)
    estimates = np.empty(len(weights))
    for i, counts in enumerate(weights):
        freq = counts[day]
        total = np.bincount(groups, weights=freq).cumsum()
        hits = np.bincount(groups, weights=freq * y)
        precision = hits.cumsum() / np.maximum(total, 1)
        estimates[i] = (precision * hits).sum() / hits.sum() if hits.sum() else np.nan
    return estimates


def paired_intervals(frame: pd.DataFrame, draws=1000, block=7, seed=2026) -> pd.DataFrame:
    """Resample observed decisions, never reset the cap or refit on shuffled time series."""
    day, dates = pd.factorize(frame.target.dt.tz_convert(TZ).dt.date, sort=True)
    weights = day_weights(len(dates), draws, block, seed)

    def totals(mask):
        return weights @ np.bincount(day, weights=mask)

    paired = frame.paired.to_numpy()
    y = frame.positive.to_numpy()[paired]
    known = totals(frame.onset)
    metrics = {}
    for name in METHODS:
        alert = frame[name + "_alert"]
        warned = totals(frame[name + "_warned"])
        metrics[name] = {
            "ap": bootstrap_ap(frame[name].to_numpy()[paired], y, day[paired], weights),
            "false_alerts": totals(alert & frame.labelled & ~frame.positive),
            "warned_onsets": warned,
            "onset_recall": warned / np.where(known > 0, known, np.nan),
        }
    rows = []
    base = METHODS[0]
    for name in METHODS[1:]:
        for metric, sample in metrics[name].items():
            diff = sample - metrics[base][metric]
            valid = diff[1:][np.isfinite(diff[1:])]
            if not len(valid) or not np.isfinite(diff[0]):
                raise ValueError("Insufficient labelled events for paired uncertainty")
            lower, upper = np.quantile(valid, [.025, .975])
            rows.append(dict(model=name, reference=base, metric=metric, delta=diff[0],
                             lower_95=lower, upper_95=upper, valid_draws=len(valid),
                             draws=draws, block_days=block, seed=seed))
    return pd.DataFrame(rows)


def main():
    panel = load_panel()
    result, frame = study(panel)
    result["snapshot_sha256"] = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    audit = ["node", "issue", "target", "run", "final", "level", "season", "labelled",
             "paired", "positive", "onset"]
    audit += [name + suffix for name in METHODS for suffix in ("", "_cutoff", "_alert", "_warned")]
    frame[audit].to_csv(PREDICTIONS, index=False, lineterminator="\n",
                        compression={"method": "gzip", "mtime": 0})
    paired_intervals(frame).to_csv(UNCERTAINTY, index=False, float_format="%.10g")
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
