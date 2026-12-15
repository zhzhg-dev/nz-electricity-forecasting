"""Check the extra tree control without training the optional neural models."""
import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.demand_v2 import HORIZON_STEPS, SLOT, boundary, features
from src.models.v4_deep_data import DELAYS, HISTORY
from src.models.v4_deep_tree import KEY, delayed_features, summarize


@pytest.mark.parametrize("delay", DELAYS)
def test_masked_tree_features_equal_real_requests_with_gaps(delay):
    grid = pd.date_range(boundary("2025-12-01"), periods=HISTORY + 90, freq=SLOT)
    raw = pd.Series(np.random.default_rng(17).normal(1500., 200., len(grid)), index=grid)
    issues = grid[[HISTORY, HISTORY + 28]]
    raw.loc[issues[0] - 20 * SLOT] = np.nan
    raw.loc[issues[1] - (4 * 336 - 12) * SLOT] = np.nan
    for h in HORIZON_STEPS:
        batch = delayed_features(raw, issues, h, delay)
        for issue in issues:
            request = raw.loc[issue - HISTORY * SLOT:issue].copy()
            request.iloc[-(delay + 1):] = np.nan
            expected = features(request, h)[0].loc[issue]
            np.testing.assert_allclose(batch.loc[issue], expected, atol=1e-9, rtol=0,
                                       equal_nan=True)


def test_tree_control_reconciles_all_issued_keys_and_november():
    out = PATHS.reports
    tree = pd.read_csv(out / "v4_tree_predictions.csv.gz")
    deep = pd.read_csv(out / "v4_deep_predictions.csv.gz").rename(
        columns={"missing_slots": "delay_slots"}
    )
    paired = tree.merge(deep, on=KEY, how="outer", validate="one_to_one")
    release = pd.read_csv(
        PATHS.processed / "forward_predictions.csv.gz",
        usecols=KEY[:2] + ["split", "actual_mw", "target_start_utc", "tree_mw"],
        parse_dates=["target_start_utc"],
    ).rename(columns={"tree_mw": "released"})
    rows = paired.merge(release, on=KEY[:2], how="outer", validate="many_to_one")
    assert len(rows) == len(DELAYS) * len(release)
    assert not rows.isna().any().any()
    prompt = rows[rows.delay_slots == 0]
    np.testing.assert_allclose(prompt.tree_mw, prompt.released, atol=1e-5, rtol=0)
    by = ["split", "horizon_hours", "delay_slots"]
    saved = pd.read_csv(out / "v4_deep_tree.csv").set_index(by, verify_integrity=True)
    rebuilt = summarize(rows).set_index(by)
    pd.testing.assert_frame_equal(saved.sort_index(), rebuilt.sort_index(), atol=1e-8, rtol=0)
    previous = pd.read_csv(out / "lag_study.csv").rename(columns={"missing_slots": "delay_slots"})
    ref = previous.set_index(by[1:]).tree_mae
    november = saved.loc["Nov 2026"].tree_mae.reindex(ref.index)
    np.testing.assert_allclose(november, ref, atol=1e-6, rtol=0)
