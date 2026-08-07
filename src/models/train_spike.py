"""Leakage-safe price-spike classifier training."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from src.config import PATHS, load_config
from src.features.build_features import build_model_frame
from src.models.evaluate import spike_metrics
from src.models.features import spike_features

LOGGER = logging.getLogger(__name__)


def fit_spike_threshold(training_prices: pd.Series, percentile: float) -> float:
    """Fit the spike threshold strictly from training-period prices."""
    if not 0 < percentile < 1:
        raise ValueError("percentile must be between zero and one")
    clean = pd.to_numeric(training_prices, errors="coerce").dropna()
    if clean.empty:
        raise ValueError("Cannot fit a spike threshold without training prices")
    return float(clean.quantile(percentile))


def _estimators(config: dict[str, Any]) -> dict[str, Pipeline]:
    seed = config["project"]["random_seed"]
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.5, class_weight="balanced", max_iter=1000, random_state=seed
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=config["models"]["random_forest_estimators"],
                        min_samples_leaf=3,
                        max_depth=config["models"]["tree_max_depth"],
                        max_features=0.7,
                        class_weight="balanced_subsample",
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
                    HistGradientBoostingClassifier(
                        max_iter=config["models"]["boosting_iterations"],
                        learning_rate=0.07,
                        max_leaf_nodes=31,
                        l2_regularization=0.5,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def train_spike_models(base: pd.DataFrame | None = None) -> dict[str, Any]:
    """Train candidates, select by validation PR-AUC and evaluate untouched holdout."""
    config = load_config()
    if base is None:
        base = pd.read_csv(PATHS.processed / "features.csv", parse_dates=["timestamp_utc"])
    horizon = 2
    features = spike_features(config)
    frame = build_model_frame(base, horizon, config).dropna(
        subset=features + ["target_price_nzd_mwh", "target_timestamp_utc"]
    )
    threshold_fit_end = pd.Timestamp(config["validation"]["validation_start"], tz="UTC")
    test_start = pd.Timestamp(config["validation"]["test_start"], tz="UTC")
    threshold = fit_spike_threshold(
        frame.loc[frame["target_timestamp_utc"] < threshold_fit_end, "target_price_nzd_mwh"],
        config["validation"]["spike_percentile"],
    )
    frame["is_spike"] = (frame["target_price_nzd_mwh"] > threshold).astype(int)
    train = frame[frame["target_timestamp_utc"] < threshold_fit_end]
    valid = frame[
        (frame["target_timestamp_utc"] >= threshold_fit_end)
        & (frame["target_timestamp_utc"] < test_start)
    ]
    pretest = frame[frame["target_timestamp_utc"] < test_start]
    test = frame[frame["target_timestamp_utc"] >= test_start]
    threshold_sensitivity = []
    for percentile in (0.95, 0.975, 0.99):
        candidate_threshold = fit_spike_threshold(train["target_price_nzd_mwh"], percentile)
        threshold_sensitivity.append(
            {
                "percentile": percentile,
                "threshold_nzd_mwh": candidate_threshold,
                "training_events": int((train["target_price_nzd_mwh"] > candidate_threshold).sum()),
                "validation_events": int((valid["target_price_nzd_mwh"] > candidate_threshold).sum()),
                "test_events": int((test["target_price_nzd_mwh"] > candidate_threshold).sum()),
                "validation_prevalence": float((valid["target_price_nzd_mwh"] > candidate_threshold).mean()),
                "test_prevalence": float((test["target_price_nzd_mwh"] > candidate_threshold).mean()),
            }
        )
    validation_metrics: dict[str, dict] = {}
    for name, estimator in _estimators(config).items():
        fitted = clone(estimator).fit(train[features], train["is_spike"])
        probability = fitted.predict_proba(valid[features])[:, 1]
        validation_metrics[name] = spike_metrics(valid["is_spike"], probability)
    selected_name = max(validation_metrics, key=lambda name: validation_metrics[name]["pr_auc"])
    selected_for_cutoff = clone(_estimators(config)[selected_name]).fit(train[features], train["is_spike"])
    validation_probability = selected_for_cutoff.predict_proba(valid[features])[:, 1]
    cutoff_grid = np.linspace(0.05, 0.95, 181)
    probability_cutoff = float(
        max(cutoff_grid, key=lambda cutoff: f1_score(valid["is_spike"], validation_probability >= cutoff))
    )
    selected = clone(_estimators(config)[selected_name]).fit(pretest[features], pretest["is_spike"])
    probability = selected.predict_proba(test[features])[:, 1]
    final_metrics = spike_metrics(test["is_spike"], probability, cutoff=probability_cutoff)

    candidate_test_metrics = {}
    for name, estimator in _estimators(config).items():
        fitted = selected if name == selected_name else clone(estimator).fit(pretest[features], pretest["is_spike"])
        candidate_test_metrics[name] = spike_metrics(
            test["is_spike"], fitted.predict_proba(test[features])[:, 1]
        )
    artifact = {
        "model": selected,
        "features": features,
        "spike_price_threshold": threshold,
        "probability_cutoff": probability_cutoff,
        "horizon": horizon,
    }
    joblib.dump(artifact, PATHS.models / "spike_h2.joblib", compress=3)

    predictions = test[["target_timestamp_utc", "target_price_nzd_mwh", "target_demand_mw"]].copy()
    predictions["is_spike"] = test["is_spike"].to_numpy()
    predictions["spike_probability"] = probability
    predictions["selected_model"] = selected_name
    predictions.to_csv(PATHS.processed / "spike_predictions.csv", index=False)

    sample = test.sample(min(3000, len(test)), random_state=config["project"]["random_seed"])
    importance = permutation_importance(
        selected,
        sample[features],
        sample["is_spike"],
        scoring="average_precision",
        n_repeats=3,
        random_state=config["project"]["random_seed"],
        n_jobs=-1,
    )
    importance_frame = pd.DataFrame(
        {"feature": features, "importance": importance.importances_mean}
    ).sort_values("importance", ascending=False)
    importance_frame.to_csv(PATHS.reports / "spike_feature_importance.csv", index=False)
    results = {
        "horizon": "1 hour",
        "horizon_periods": horizon,
        "spike_percentile": config["validation"]["spike_percentile"],
        "spike_price_threshold_nzd_mwh": threshold,
        "threshold_fit_end_exclusive": config["validation"]["validation_start"],
        "selected_model": selected_name,
        "decision_cutoff_selected_on_validation": probability_cutoff,
        "validation_metrics": validation_metrics,
        "selected_validation_metrics_at_decision_cutoff": spike_metrics(
            valid["is_spike"], validation_probability, cutoff=probability_cutoff
        ),
        "test_metrics": final_metrics,
        "candidate_test_metrics": candidate_test_metrics,
        "threshold_sensitivity": threshold_sensitivity,
        "train_rows": int(len(train)),
        "validation_rows": int(len(valid)),
        "test_rows": int(len(test)),
    }
    (PATHS.reports / "spike_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    LOGGER.info("Spike model selected %s at price threshold %.2f", selected_name, threshold)
    return results


if __name__ == "__main__":
    train_spike_models()
