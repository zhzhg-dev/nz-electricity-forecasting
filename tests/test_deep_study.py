"""No torch required to verify the published deep-model comparison."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import block_bounds


def test_deep_results_match_every_released_case():
    keys = ["issue_utc", "horizon_hours"]
    release = pd.read_csv(
        PATHS.processed / "forward_predictions.csv.gz", parse_dates=["target_start_utc"],
        usecols=[*keys, "target_start_utc", "split", "baseline_mw", "blend_mw", "actual_mw"],
    )
    deep = pd.read_csv(PATHS.reports / "deep_study_predictions.csv.gz")
    run = json.loads((PATHS.reports / "deep_study_run.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(PATHS.reports / "deep_study.csv").set_index(
        ["split", "horizon_hours"], verify_integrity=True
    )
    paired = release.merge(deep, on=keys, how="outer", validate="one_to_one")
    assert not paired.isna().any().any()
    assert len(paired) == run["scored_rows"] == len(release)
    assert paired.issue_utc.nunique() == run["test_origins"]
    groups = paired.groupby(["split", "horizon_hours"])
    assert set(groups.groups) == set(scores.index) and len(scores) == 8
    for key, part in groups:
        report = scores.loc[key]
        assert len(part) == report.n
        for name in ("baseline", "blend", "patchtst", "tft"):
            errors = (part[name + "_mw"] - part.actual_mw).abs()
            assert np.isfinite(errors).all()
            assert errors.mean() == pytest.approx(report[name + "_mae"], abs=1e-8)
            if name in ("patchtst", "tft"):
                diff = errors - (part.blend_mw - part.actual_mw).abs()
                observed = [diff.mean(), *block_bounds(part.target_start_utc, diff)]
                expected = [report[name + suffix] for suffix in ("_delta", "_lo", "_hi")]
                np.testing.assert_allclose(observed, expected, atol=1e-8, rtol=0)


def test_deep_windows_ignore_unfinished_observations_and_future_labels():
    torch = pytest.importorskip("torch")
    from src.models.deep_study import prepare

    cut = boundary("2025-01-01")
    grid = pd.date_range(cut - 1200 * SLOT, periods=1600, freq=SLOT)
    demand = pd.Series(np.random.default_rng(15).normal(500, 50, size=len(grid)), index=grid)
    # An internal gap must not be filled from the right or treated as an available label.
    demand.iloc[800] = np.nan
    original = prepare(demand)
    demand.loc[cut:] += 5000
    changed = prepare(demand)
    train = original.issue[original.train]
    assert train.max() + 49 * SLOT == cut
    for h in (1, 2, 12, 48):
        assert grid[800] - h * SLOT not in train
    np.testing.assert_array_equal(original.train, changed.train)
    for name in ("scale", "center"):
        np.testing.assert_array_equal(getattr(original, name), getattr(changed, name))
    torch.testing.assert_close(original.response, changed.response, rtol=0, atol=0)
    before = original.issue <= cut
    np.testing.assert_array_equal(original.anchors[before], changed.anchors[before])
    for inputs in ("past", "known"):
        torch.testing.assert_close(
            getattr(original, inputs)[before], getattr(changed, inputs)[before], rtol=0, atol=0
        )


def test_network_shapes_gradients_and_decoder_causality():
    torch = pytest.importorskip("torch")
    from src.models.deep_networks import (
        KNOWN, LEADS, LOOKBACK, PAST, PatchTST, TemporalFusionTransformer,
    )

    torch.manual_seed(100)
    past = torch.randn(3, LOOKBACK, PAST)
    known = torch.randn(3, LEADS, KNOWN)
    for model in (PatchTST(), TemporalFusionTransformer()):
        model.eval()
        result = model(past, known)
        assert result.shape == (3, LEADS)
        result.abs().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        altered = known.clone()
        altered[:, -1] += 100
        torch.testing.assert_close(result[:, :-1], model(past, altered)[:, :-1])
