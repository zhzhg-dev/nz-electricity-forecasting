"""Annual Q-base contract, using a cheap deterministic model in both paths."""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, boundary
from src.v6 import long_gap
from src.v7 import years
from src.v8 import experiment, qbase


class _Stub:
    def __init__(self, **params):
        assert params == years.PARAMS

    def fit(self, x, y):
        self.offset = y.mean()+x.shape[1]
        return self

    def predict(self, x, thread_count):
        assert thread_count == years.PARAMS["thread_count"]
        return self.offset+x[:, -1]*.01


def test_oot_context_and_schedule(monkeypatch):
    monkeypatch.setattr(qbase, "CatBoostRegressor", _Stub)
    monkeypatch.setattr(experiment, "CatBoostRegressor", _Stub)
    grid = pd.date_range(boundary("2023-01-01"), boundary("2026-12-01"),
                         freq=SLOT, inclusive="left")
    demand = pd.Series(1200.+np.sin(np.arange(len(grid))/33)*60, index=grid)
    missing = boundary("2025-07-01")
    demand.loc[missing] = np.nan
    panel, features = qbase.build(demand)
    lead = experiment.LEAD*SLOT
    expected = pd.date_range(boundary("2024-01-01"), boundary("2026-12-01")-lead,
                             freq=SLOT, inclusive="left", name="issue_utc")
    pd.testing.assert_index_equal(panel.index, expected)
    assert panel.scored.dtype == bool
    pd.testing.assert_index_equal(panel.index[panel.scored], experiment.calendar(
        demand, 2025).index.append(experiment.calendar(demand, 2026).index))
    for year in (2024, 2025, 2026):
        first = boundary(f"{year}-01-01")
        last = panel.at[first, "last_train_target_end_utc"]
        assert last == boundary(f"{year-1}-12-24")
        assert last+years.BUFFER <= first-years.MARGIN
        if year < 2026:
            ny = boundary(f"{year+1}-01-01")
            tail = panel.loc[ny-lead:ny-SLOT]
            assert len(tail) == experiment.LEAD and not tail.scored.any()
            assert tail.target_utc.iloc[-1] == ny+lead-SLOT
            assert (tail.fit_cutoff_utc == first-years.MARGIN).all()
            assert panel.at[ny, "fit_cutoff_utc"] == ny-years.MARGIN
    direct = panel.index[panel.route == "direct"]
    fallback = missing+(experiment.GAP+1)*SLOT
    assert missing-lead in direct and panel.at[missing-lead, "scored"]
    assert panel.at[fallback, "route"] == "missing_last" and panel.at[fallback, "scored"]
    assert set(features) == set(experiment.ARMS)
    prior, _ = experiment.fold(demand, 2025)
    x, _ = long_gap.design(demand, demand.index.get_indexer(direct), experiment.GAP)
    _, clock, sun = experiment.blocks(demand, direct, x)
    basic = ["base", "weekly", "ramp", "holiday", "weekend", "sin", "cos", "volatility"]
    for arm, context in features.items():
        pd.testing.assert_series_equal(panel.loc[prior.index, arm], prior[arm])
        assert panel.at[fallback, arm] == panel.at[fallback, "weekly"]
        pd.testing.assert_index_equal(context.index, direct)
        columns = basic.copy()
        if arm[1] == "1":
            columns.extend(clock.drop(columns="fallback_n"))
        if arm[2] == "1":
            columns.extend(sun)
            pd.testing.assert_frame_equal(context[sun.columns], sun.set_axis(direct))
        assert context.columns.tolist() == columns
        np.testing.assert_array_equal(context.base, panel.loc[direct, arm])
        np.testing.assert_array_equal(context.weekly, context.base-x[:, 4])
        np.testing.assert_array_equal(context.ramp, context.base-x[:, 5])
