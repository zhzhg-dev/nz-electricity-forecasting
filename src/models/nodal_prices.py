"""One-hour continuous NZD/MWh forecasts, paired with the archived PRSS price."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.nodal_study import (
    FEATURES, HALF_HOUR, HORIZON, NODES, PRICE_MATURITY, STOP, TEST, TRAIN_START, TZ,
    day_weights, load_panel, local_midnight, prepare,
)

MODELS = ("official_prss", "ridge_residual", "hgb_residual")
REPORT = PATHS.reports / "nodal_prices.csv"
LEDGER = PATHS.reports / "nodal_prices_predictions.csv.gz"


def price_month(data, start, stop):
    fit = start - HORIZON
    mature = data.target + HALF_HOUR + PRICE_MATURITY <= fit
    train = data.loc[data.paired & mature & data.target.ge(local_midnight(TRAIN_START))]
    test = data.loc[data.eligible & data.target.ge(start) & data.target.lt(stop)]
    if train.empty or test.empty:
        raise ValueError("Need mature training labels and eligible PRSS forecasts")
    output = test[["node", "issue", "target", "run", "final", "positive"]].copy()
    output["fit"] = fit
    output["last_train_target"] = train.target.max()
    output["official_prss"] = test.prss
    corrections = {
        "ridge_residual": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                        StandardScaler(), Ridge(alpha=10)),
        "hgb_residual": HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=60, max_leaf_nodes=15, min_samples_leaf=40,
            learning_rate=.05, l2_regularization=1, early_stopping=False, random_state=42,
        ),
    }
    for name, model in corrections.items():
        model.fit(train[FEATURES], train.final - train.prss)
        output[name] = test.prss + model.predict(test[FEATURES])
    return output


def replay(panel):
    months = pd.date_range(TEST, STOP, freq="MS", tz=TZ).tz_convert("UTC")
    parts = []
    with threadpool_limits(limits=1):
        for node in NODES:
            frame = prepare(panel.loc[panel.node.eq(node)])
            for start, stop in zip(months, months[1:]):
                parts.append(price_month(frame, start, stop))
    return pd.concat(parts, ignore_index=True)


def summarize(frame):
    """Recompute both losses in each common bootstrap draw, including zero-spike days."""
    start, stop = (pd.Timestamp(day, tz=TZ) for day in (TEST, STOP))
    days = pd.date_range(start, stop, freq="D", inclusive="left")
    weights = day_weights(len(days), draws=1000, block=7, seed=2026)
    paired = frame.dropna(subset=["final"]).copy()
    if not np.isfinite(paired[[*MODELS, "final"]]).all().all():
        raise ValueError("Require paired finite prices")
    paired["day"] = days.get_indexer(paired.target.dt.tz_convert(TZ).dt.normalize())
    rows = []
    for node, group in [("overall", paired), *paired.groupby("node")]:
        for label, part in (("all", group), ("spike", group.loc[group.positive])):
            counts = weights @ np.bincount(part.day, minlength=len(days))
            if (counts == 0).any():
                raise ValueError("Insufficient labels for paired uncertainty")
            reference = {}
            for model in MODELS:
                error = (part[model] - part.final).to_numpy()
                record = dict(node=node, slice=label, model=model, n=len(part))
                for metric, loss in (("mae", np.abs(error)), ("rmse", error ** 2)):
                    daily = np.bincount(part.day, weights=loss, minlength=len(days))
                    sample = (weights @ daily) / counts
                    if metric == "rmse":
                        sample = np.sqrt(sample)
                    difference = sample - reference.setdefault(metric, sample)
                    record[metric] = sample[0]
                    record["delta_" + metric] = difference[0]
                    low, high = np.quantile(difference[1:], [.025, .975])
                    record[metric + "_lo"], record[metric + "_hi"] = low, high
                rows.append(record)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    predictions = replay(load_panel())
    results = summarize(predictions)
    predictions.to_csv(LEDGER, index=False, lineterminator="\n",
                       compression={"method": "gzip", "mtime": 0})
    results.to_csv(REPORT, index=False, float_format="%.9f", lineterminator="\n")
    print(results.to_string(index=False))
