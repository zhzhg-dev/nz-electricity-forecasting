"""Chronological training for multi-horizon demand forecasts."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PATHS, load_config
from src.features.build_features import build_model_frame
from src.models.baselines import evaluate_baselines
from src.models.evaluate import demand_metrics
from src.models.features import demand_feature_groups

LOGGER = logging.getLogger(__name__)


@dataclass
class DemandTrainingResult:
    metrics: list[dict[str, Any]]
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame
    ablation: pd.DataFrame


def _estimators(config: dict[str, Any]) -> dict[str, Pipeline]:
    seed = config["project"]["random_seed"]
    return {
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "extra_trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=config["models"]["extra_trees_estimators"],
                        min_samples_leaf=3,
                        max_depth=config["models"]["tree_max_depth"],
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=config["models"]["boosting_iterations"],
                        learning_rate=0.08,
                        max_leaf_nodes=31,
                        l2_regularization=0.2,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _walk_forward_splits(frame: pd.DataFrame, horizon: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Three expanding-window folds ending before the final holdout."""
    times = pd.to_datetime(frame["target_timestamp_utc"], utc=True)
    boundaries = [
        ("2023-07-01", "2024-01-01"),
        ("2024-01-01", "2024-07-01"),
        ("2024-07-01", "2025-01-01"),
    ]
    splits = []
    for valid_start, valid_end in boundaries:
        train_idx = np.flatnonzero((times < pd.Timestamp(valid_start, tz="UTC")).to_numpy())
        valid_idx = np.flatnonzero(
            ((times >= pd.Timestamp(valid_start, tz="UTC")) & (times < pd.Timestamp(valid_end, tz="UTC"))).to_numpy()
        )
        if horizon:
            train_idx = train_idx[:-horizon] if len(train_idx) > horizon else train_idx[:0]
        splits.append((train_idx, valid_idx))
    return splits


def _valid_rows(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return frame.dropna(subset=features + ["target_demand_mw", "target_timestamp_utc"]).copy()


def train_demand_models(base: pd.DataFrame | None = None) -> DemandTrainingResult:
    """Train, select and evaluate demand models for all configured horizons."""
    config = load_config()
    if base is None:
        base = pd.read_csv(PATHS.processed / "features.csv", parse_dates=["timestamp_utc"])
    # The validation ablation shows market-price features add no demand value;
    # keep lags + weather as the final feature set.
    features = demand_feature_groups(config)["calendar_lags_weather"]
    test_start = pd.Timestamp(config["validation"]["test_start"], tz="UTC")
    all_metrics: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    importance_frames: list[pd.DataFrame] = []

    for label, horizon in config["features"]["horizons"].items():
        frame = _valid_rows(build_model_frame(base, horizon, config), features)
        pretest = frame[frame["target_timestamp_utc"] < test_start].copy()
        test = frame[frame["target_timestamp_utc"] >= test_start].copy()
        estimators = _estimators(config)
        cv_scores: dict[str, list[float]] = {name: [] for name in estimators}
        residuals: dict[str, list[float]] = {name: [] for name in estimators}

        for train_idx, valid_idx in _walk_forward_splits(pretest, horizon):
            train = pretest.iloc[train_idx]
            valid = pretest.iloc[valid_idx]
            for name, estimator in estimators.items():
                fitted = clone(estimator).fit(train[features], train["target_demand_mw"])
                predicted = fitted.predict(valid[features])
                cv_scores[name].append(demand_metrics(valid["target_demand_mw"], predicted)["mae"])
                residuals[name].extend((valid["target_demand_mw"].to_numpy() - predicted).tolist())

        best_cv = min(float(np.mean(values)) for values in cv_scores.values())
        # Prefer the compact boosting artifact when it is within 2% of the best
        # expanding-window MAE; otherwise keep the outright validation winner.
        selected_name = (
            "hist_gradient_boosting"
            if float(np.mean(cv_scores["hist_gradient_boosting"])) <= best_cv * 1.02
            else min(cv_scores, key=lambda name: float(np.mean(cv_scores[name])))
        )
        model = clone(estimators[selected_name]).fit(pretest[features], pretest["target_demand_mw"])
        predicted = model.predict(test[features])
        interval_width = float(
            np.quantile(np.abs(residuals[selected_name]), config["validation"]["prediction_interval_coverage"])
        )
        baseline_scores = evaluate_baselines(test)
        strongest_baseline = min(baseline_scores, key=lambda name: baseline_scores[name]["mae"])

        for name, estimator in estimators.items():
            fitted = model if name == selected_name else clone(estimator).fit(pretest[features], pretest["target_demand_mw"])
            model_pred = predicted if name == selected_name else fitted.predict(test[features])
            score = demand_metrics(test["target_demand_mw"], model_pred)
            all_metrics.append(
                {
                    "horizon": label,
                    "horizon_periods": horizon,
                    "model": name,
                    "selected": name == selected_name,
                    "cv_mae_mean": float(np.mean(cv_scores[name])),
                    "cv_mae_std": float(np.std(cv_scores[name])),
                    **score,
                    "strongest_baseline": strongest_baseline,
                    "strongest_baseline_mae": baseline_scores[strongest_baseline]["mae"],
                    "improvement_vs_baseline_pct": float(
                        (baseline_scores[strongest_baseline]["mae"] - score["mae"])
                        / baseline_scores[strongest_baseline]["mae"]
                        * 100
                    ),
                }
            )
        for baseline_name, score in baseline_scores.items():
            all_metrics.append(
                {
                    "horizon": label,
                    "horizon_periods": horizon,
                    "model": f"baseline_{baseline_name}",
                    "selected": False,
                    **score,
                }
            )

        joblib.dump(
            {
                "model": model,
                "features": features,
                "feature_medians": pretest[features].median().to_dict(),
                "interval_width": interval_width,
                "horizon": horizon,
            },
            PATHS.models / f"demand_h{horizon}.joblib",
            compress=3,
        )
        out = test[["target_timestamp_utc", "target_demand_mw", "price_nzd_mwh"]].copy()
        out["horizon"] = label
        out["horizon_periods"] = horizon
        out["prediction_mw"] = predicted
        out["lower_mw"] = predicted - interval_width
        out["upper_mw"] = predicted + interval_width
        out["selected_model"] = selected_name
        prediction_frames.append(out)

        sample = test.sample(min(2500, len(test)), random_state=config["project"]["random_seed"])
        importance = permutation_importance(
            model,
            sample[features],
            sample["target_demand_mw"],
            scoring="neg_mean_absolute_error",
            n_repeats=3,
            random_state=config["project"]["random_seed"],
            n_jobs=-1,
        )
        importance_frames.append(
            pd.DataFrame(
                {"feature": features, "importance": importance.importances_mean, "horizon": label}
            ).sort_values("importance", ascending=False)
        )
        LOGGER.info("Demand horizon %s selected %s", label, selected_name)

    ablation = run_ablation(base, config)
    metrics_frame = pd.DataFrame(all_metrics)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True)
    importance_frame = pd.concat(importance_frames, ignore_index=True)
    metrics_frame.to_csv(PATHS.reports / "demand_metrics.csv", index=False)
    predictions_frame.to_csv(PATHS.processed / "demand_predictions.csv", index=False)
    importance_frame.to_csv(PATHS.reports / "demand_feature_importance.csv", index=False)
    ablation.to_csv(PATHS.reports / "ablation.csv", index=False)
    return DemandTrainingResult(all_metrics, predictions_frame, importance_frame, ablation)


def run_ablation(base: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Measure incremental feature-group value on the 1-hour validation block."""
    horizon = 2
    frame = build_model_frame(base, horizon, config)
    train_end = pd.Timestamp(config["validation"]["validation_start"], tz="UTC")
    valid_end = pd.Timestamp(config["validation"]["test_start"], tz="UTC")
    rows = []
    for group_name, features in demand_feature_groups(config).items():
        clean = _valid_rows(frame, features)
        train = clean[clean["target_timestamp_utc"] < train_end]
        valid = clean[(clean["target_timestamp_utc"] >= train_end) & (clean["target_timestamp_utc"] < valid_end)]
        model = _estimators(config)["hist_gradient_boosting"].fit(train[features], train["target_demand_mw"])
        score = demand_metrics(valid["target_demand_mw"], model.predict(valid[features]))
        rows.append({"feature_group": group_name, "n_features": len(features), **score})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    train_demand_models()
