"""Frozen UNI neural forecasts for the four issue-time demand horizons.

The returned frame includes in-sample rows to preserve grid alignment. Only
issuances from 1 January 2025 (NZ time) onward are out of sample.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE, boundary, features


FIT_END = boundary("2025-01-01")
SEEDS = (42, 314, 2718)
EPOCHS = 35


def examples(demand: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return past-only features, four seasonal anchors and unfilled targets."""
    issue = demand.index
    if (not isinstance(issue, pd.DatetimeIndex) or issue.empty or issue.tz is None
            or not issue.equals(pd.date_range(issue[0], periods=len(issue), freq=SLOT, tz="UTC"))
            or not issue.equals(issue.floor("30min"))):
        raise ValueError("Require an ordered UTC half-hour grid; retain missing values as NaN")

    latest = demand.shift(1)
    x = pd.DataFrame(index=issue)
    for lag in (1, 2, 3, 4, 7, 13, 25, 49, 97, 337):
        x[f"lag_{lag}"] = demand.shift(lag)
    for lag in (1, 2, 6, 48, 336):
        x[f"change_{lag}"] = latest.diff(lag)
    for width in (6, 48, 336):
        x[f"mean_{width}"] = latest.rolling(width, min_periods=width // 2).mean()
    phase = 2 * np.pi * issue.tz_convert(ZONE).dayofyear / 365.25
    x["sin_year"], x["cos_year"] = np.sin(phase), np.cos(phase)

    anchors, targets = {}, {}
    for h in HORIZON_STEPS:
        frame, targets[h], _ = features(demand, h)
        anchors[h] = frame.baseline_mw
        x[f"ramp_{h}"] = frame.baseline_mw - latest
        # A 24 h target minus one day is the not-yet-observed issue slot.
        offset = 48 if h < 48 else 96
        x[f"past_day_ramp_{h}"] = demand.shift(offset - h) - latest.shift(offset)
        x[f"past_week_ramp_{h}"] = demand.shift(336 - h) - latest.shift(336)
        x[f"past_week_load_{h}"] = demand.shift(336 - h)
        angle = 2 * np.pi * frame.hour / 24
        x[f"sin_hour_{h}"], x[f"cos_hour_{h}"] = np.sin(angle), np.cos(angle)
        x[f"weekend_{h}"] = (frame.weekday >= 5).astype(float)
        x[f"holiday_{h}"] = frame.holiday
    return x, pd.DataFrame(anchors), pd.DataFrame(targets)


def training_mask(targets: pd.DataFrame) -> pd.Series:
    """All four target half hours must have ended before fitting."""
    complete = targets.notna().all(axis=1)
    return complete & (targets.index + (max(HORIZON_STEPS) + 1) * SLOT <= FIT_END)


def fit_neural(demand: pd.Series) -> dict:
    """Fit the shared frozen residual ensemble without retaining training rows."""
    x, anchors, targets = examples(demand)
    train = training_mask(targets) & anchors.notna().all(axis=1)
    if train.sum() < 100:
        raise ValueError("Insufficient completed training examples before January 2025")
    # The fitted offset is used only for the leading rows without any historical load.
    fallback = targets.loc[train].median()
    anchors = anchors.fillna(fallback)
    residuals = (targets.loc[train] - anchors.loc[train]).to_numpy()
    impute = SimpleImputer(strategy="median", keep_empty_features=True).fit(x.loc[train])
    inputs = impute.transform(x)
    fit_rows = train.to_numpy()
    x_scale = StandardScaler().fit(inputs[fit_rows])
    inputs = x_scale.transform(inputs)
    y_scale = StandardScaler().fit(residuals)
    outputs = y_scale.transform(residuals)

    members = []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        # Fixed epochs are the training budget, not a claim of optimizer convergence.
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        for seed in SEEDS:
            model = MLPRegressor(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                batch_size=min(256, len(outputs)), learning_rate_init=0.002, alpha=0.01,
                max_iter=EPOCHS, n_iter_no_change=EPOCHS + 1,
                early_stopping=False, random_state=seed,
            )
            model.fit(inputs[fit_rows], outputs)
            members.append(model)
    return dict(impute=impute, x_scale=x_scale, y_scale=y_scale, fallback=fallback, members=members)


def predict_neural(bundle: dict, demand: pd.Series, *, last_only=False) -> pd.DataFrame:
    x, anchors, _ = examples(demand)
    if last_only:
        x, anchors = x.tail(1), anchors.tail(1)
    anchors = anchors.fillna(bundle["fallback"])
    inputs = bundle["x_scale"].transform(bundle["impute"].transform(x))
    estimates = np.zeros_like(anchors.to_numpy(dtype=float))
    for model in bundle["members"]:
        estimates += bundle["y_scale"].inverse_transform(model.predict(inputs)) / len(bundle["members"])
    return anchors + estimates


def neural_forecasts(demand: pd.Series) -> pd.DataFrame:
    """Predict mean MW for each horizon, indexed by UTC issue time, on a full grid."""
    bundle = fit_neural(demand)
    with threadpool_limits(limits=1):
        return predict_neural(bundle, demand)
