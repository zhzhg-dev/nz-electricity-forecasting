"""Issued-row checks run without torch. Network smoke tests are optional."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import block_bounds, history
from src.models.v4_deep_data import (
    DELAYS, HISTORY, LEADS, LOOKBACK, calendar, cohort, inputs, splits,
)


@pytest.mark.parametrize("missing", DELAYS)
def test_visible_window_and_calendar_ignore_hidden_and_future_measurements(missing):
    t = HISTORY + 20
    grid = pd.date_range(boundary("2025-03-12"), periods=t + 50, freq=SLOT)
    y = np.random.default_rng(28).normal(1400, 100, len(grid))
    clock = calendar(grid)
    old = t - HISTORY
    last = t - 1 - missing
    y[last - 1] = np.nan
    y[t + 1 - 4 * 336] = np.nan  # weekly median must skip, not forward-fill
    ref = inputs(y, clock, [t], missing)
    y[:old] += 5000
    y[last + 1:] += 5000
    altered = inputs(y, clock, [t], missing)
    for name in ("past", "known", "anchor", "seasonal"):
        np.testing.assert_array_equal(getattr(ref, name), getattr(altered, name))
    assert ref.past.shape == (1, LOOKBACK)
    np.testing.assert_allclose(
        ref.past[0, -2:], (y[[last - 2, last]] - 1500) / 400, rtol=1e-6
    )
    for j, h in enumerate(LEADS):
        weekly = y[t + h - 336 * np.arange(1, 5)]
        ramp = weekly[:3] - y[last - 336 * np.arange(1, 4)]
        assert ref.anchor[0, j] == pytest.approx(y[last] + ramp.mean())
        assert ref.seasonal[0, j] == pytest.approx(np.nanmedian(weekly))
    with pytest.raises(ValueError):
        inputs(y, clock, [t], missing + 20)


def test_train_and_tune_clocks_require_observed_mature_labels():
    cut = boundary("2025-01-01")
    stop = boundary("2025-07-01")
    grid = pd.date_range(cut - 2200 * SLOT, stop + 120 * SLOT, freq=SLOT)
    demand = pd.Series(1400., index=grid)
    demand.iloc[[1800, 2900]] = np.nan
    train, valid = splits(demand)
    assert grid[train[-1]] + 49 * SLOT == cut
    assert grid[valid[0]] == cut
    assert grid[valid[-1]] + 49 * SLOT == stop
    for rows in (train, valid):
        assert np.isfinite(demand.to_numpy()[rows[:, None] + LEADS]).all()


def test_v4_network_shapes_and_gradients():
    torch = pytest.importorskip("torch")
    from src.models.v4_deep_networks import NHiTS, PatchTST

    torch.manual_seed(35)
    x = torch.randn(3, LOOKBACK)
    k = torch.randn(3, len(LEADS), 23)
    for model in (NHiTS(23, 64, 0., 12), PatchTST(23, 16, 0., 48)):
        output = model(x, k)
        assert output.shape == (3, len(LEADS))
        output.abs().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_v4_release_keys_policy_predictions_and_uncertainty():
    keys = ["issue_utc", "horizon_hours"]
    dates = ["issue_utc", "target_start_utc", "target_end_utc"]
    release = PATHS.processed / "forward_predictions.csv.gz"
    ledger = PATHS.reports / "v4_deep_predictions.csv.gz"
    meta = json.loads((PATHS.reports / "v4_deep.json").read_text(encoding="utf-8"))
    for file in (release, ledger):
        assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["sha256"][file.name]
    rows = pd.read_csv(release, parse_dates=dates,
                       usecols=[*dates, "split", "horizon_hours", "actual_mw", "blend_mw"])
    demand = history(PATHS.root / "data/snapshots")
    issues, base = cohort(demand, rows)
    assert len(issues) == meta["test_origins"]
    with pytest.raises(ValueError, match="cohort"):
        cohort(demand, rows.iloc[1:])
    preds = pd.read_csv(ledger, parse_dates=["issue_utc"])
    assert len(preds) == meta["scored_rows"] == len(rows) * len(DELAYS)
    assert set(preds.missing_slots) == set(DELAYS)
    assert not preds.duplicated([*keys, "missing_slots"]).any()
    joined = preds.merge(base, on=keys, how="left", validate="many_to_one")
    assert not joined.isna().any().any()
    target = demand.index.get_indexer(joined.target_start_utc)
    weeks = demand.to_numpy()[target[:, None] - np.arange(1, 5) * 336]
    policy = np.where(joined.missing_slots == 0, joined.blend_mw, np.nanmedian(weeks, axis=1))
    np.testing.assert_allclose(policy, joined.v3_mw, rtol=0, atol=1e-6)
    by = ["split", "horizon_hours", "missing_slots"]
    scores = pd.read_csv(PATHS.reports / "v4_deep.csv").set_index(by, verify_integrity=True)
    previous = pd.read_csv(PATHS.reports / "lag_study.csv").set_index(by[1:])
    november = scores.loc["Nov 2026"].reindex(previous.index)
    np.testing.assert_allclose(
        november[["v3_mae", "lag_ramp_mae"]], previous[["served_mae", "lag_ramp_mae"]],
        rtol=0, atol=1e-6,
    )
    groups = joined.groupby(by)
    assert set(scores.index) == set(groups.groups) and len(scores) == 32
    for key, part in groups:
        report = scores.loc[key]
        assert len(part) == report.n
        for name in ("v3", "lag_ramp", "nhits", "patchtst"):
            err = (part[name + "_mw"] - part.actual_mw).abs()
            assert np.isfinite(err).all()
            assert err.mean() == pytest.approx(report[name + "_mae"], abs=1e-8)
            if name in ("nhits", "patchtst"):
                diff = err - (part.v3_mw - part.actual_mw).abs()
                observed = [diff.mean(), *block_bounds(part.target_start_utc, diff)]
                expected = [report[name + suffix] for suffix in ("_delta", "_lo", "_hi")]
                np.testing.assert_allclose(observed, expected, atol=1e-8, rtol=0)


def test_v4_search_and_epochs_follow_reported_validation_rule():
    meta = json.loads((PATHS.reports / "v4_deep.json").read_text(encoding="utf-8"))
    for name in ("nhits", "patchtst"):
        model = meta[name]
        assert len(model["trials"]) == meta["trials"]
        best = min(model["trials"], key=lambda x: min(x["validation_mae"]))
        assert model["params"] == best["params"]
        assert [x["seed"] for x in model["members"]] == [42, 314, 2718]
        for member in model["members"]:
            assert len(member["validation_mae"]) == meta["epochs"]
            assert member["best_epoch"] == 1 + np.argmin(member["validation_mae"])
