import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.models.nodal_prices import (
    HALF_HOUR, HORIZON, LEDGER, MODELS, PRICE_MATURITY, REPORT, TEST, load_panel,
    local_midnight, prepare, price_month, summarize,
)


def test_prices_ignore_unavailable_labels_including_missing_future_truth():
    start = local_midnight(TEST)
    panel = load_panel()
    raw = panel.loc[panel.node.eq("BEN2201") & panel.target.le(start)].copy()
    changed = raw.copy()
    changed.loc[raw.target + HALF_HOUR + PRICE_MATURITY > start - HORIZON, "final"] = np.nan
    with threadpool_limits(limits=1):
        before, after = [price_month(prepare(x), start, start + HALF_HOUR) for x in (raw, changed)]
    assert len(after) == 1 and after.final.isna().all()
    pd.testing.assert_frame_equal(before[list(MODELS)], after[list(MODELS)])


def test_published_price_scores_maturity_and_prss_alignment():
    frame = pd.read_csv(LEDGER, parse_dates=["issue", "target", "run", "last_train_target", "fit"],
                        float_precision="round_trip")
    panel = load_panel()
    expected = panel.loc[panel.target.ge(local_midnight(TEST)) & panel.prss.notna()].reset_index(drop=True)
    for key in ("node", "issue", "target", "run", "final"):
        pd.testing.assert_series_equal(expected[key], frame[key])
    assert frame.official_prss.equals(expected.prss)
    assert (frame.last_train_target + HALF_HOUR + PRICE_MATURITY <= frame.fit).all()
    assert (frame.fit <= frame.issue).all() and frame.fit.nunique() == 12
    report = pd.read_csv(REPORT)
    pd.testing.assert_frame_equal(report, summarize(frame), atol=1e-8, rtol=0)
    assert len(report) == 24
    for row in report.itertuples():
        group = frame if row.node == "overall" else frame[frame.node.eq(row.node)]
        if row.slice == "spike":
            group = group.loc[group.positive]
        err = group[row.model] - group.final
        assert row.n == len(group)
        assert row.mae == pytest.approx(err.abs().mean())
        assert row.rmse == pytest.approx(np.sqrt((err ** 2).mean()))
