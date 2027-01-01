"""Rebuild the frozen Q101 point comparison, without using an external ledger."""
import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import ZONE
from src.v7 import quantiles
from src.v8 import qfit


def predict(panel, context, wx):
    direct = panel.loc[panel.route.eq("direct")]
    base, values = qfit._inputs(direct, {"D10": context}, wx, ("Q101",))["D10"]
    x = np.column_stack([values, wx.loc[direct.index].to_numpy(float)])
    valid = np.isfinite(x).all(axis=1)
    y = direct.actual_mw.to_numpy(float)
    periods = direct.index.tz_convert(ZONE).tz_localize(None).to_period("M")
    ends = pd.DatetimeIndex(direct.target_end_utc)
    rows = direct.scored.to_numpy(bool)
    pred = pd.Series(np.nan, index=panel.index, name="q101_mw")
    for month in periods[rows].unique():
        cutoff = month.start_time.tz_localize(ZONE).tz_convert("UTC")-quantiles.MARGIN
        train = valid & np.isfinite(y) & (ends+quantiles.LOCK <= cutoff)
        test = valid & rows & (periods == month)
        dates = direct.target_utc.iloc[train].dt.tz_convert(ZONE).dt.normalize().nunique()
        if train.sum() < qfit.MIN_TRAIN or dates < qfit.MIN_DAYS or not test.any():
            raise ValueError("unexpected Q101 training or evaluation support")
        q, _ = qfit._predict(x, y, base, train, test)
        pred.loc[direct.index[test]] = q[:, 1]
    # Reconcile all target months, not just the pooled loss.
    prior = pd.read_csv(PATHS.reports/"v8q/scores.csv")
    prior = prior[(prior.lag_hours == 8) & (prior.model == "Q101")]
    labels = panel.target_utc.dt.tz_convert(ZONE).dt.strftime("%Y-%m")
    errors = (pred-panel.actual_mw).dropna()
    observed = errors.groupby(labels.reindex(errors.index)).agg(
        n="size", mae_mw=lambda e: e.abs().mean(), rmse_mw=lambda e: np.sqrt((e*e).mean()))
    expected = prior[prior.period.str.contains("-")].set_index("period")
    if len(observed) != 22 or not observed.index.equals(expected.index):
        raise ValueError("changed Q101 target months")
    np.testing.assert_allclose(observed, expected[observed.columns], atol=.0001, rtol=0)
    return pred
