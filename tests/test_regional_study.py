import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.regional_study import HOURS, REGIONS, SLOT, SNAPSHOT, prepare_region, read_panel, region_examples


def test_inputs_stop_at_last_completed_slot_and_targets_begin_at_exact_leads():
    times = pd.date_range("2023-03-01", periods=700, freq="30min", tz="UTC")
    demand = pd.Series(np.arange(len(times), dtype=float), index=times)
    issue = times[500]
    x, targets = region_examples(demand, "UNI")
    changed = demand.copy()
    changed.loc[issue:] += 1000
    new_x, _ = region_examples(changed, "UNI")
    pd.testing.assert_series_equal(x.loc[issue], new_x.loc[issue])
    assert x.at[issue, "load_lag_1"] == demand.loc[issue - SLOT]
    for h in HOURS:
        assert targets.at[issue, h] == demand.loc[issue + pd.Timedelta(hours=h)]


def test_fold_purges_unfinished_targets_and_keeps_scales_training_only():
    times = pd.date_range("2023-03-01", periods=1400, freq="30min", tz="UTC")
    demand = pd.Series(np.arange(len(times), dtype=float), index=times)
    cutoff, stop = times[900], times[1200]
    examples = region_examples(demand, "USI")
    x, _, evaluation, _, mean, scale = prepare_region(demand, examples, cutoff, stop)
    assert x.index.max() + pd.Timedelta(hours=24) + SLOT <= cutoff
    assert evaluation.index.min() == cutoff
    assert evaluation.index.max() + pd.Timedelta(hours=24) + SLOT <= stop
    assert mean == np.mean(demand.iloc[:900].to_numpy())
    assert scale == np.std(demand.iloc[:900].to_numpy())


def test_published_matrix_contains_four_contenders_on_matched_fold_counts():
    scores = pd.read_csv(Path(__file__).resolve().parents[1] / "reports/regional_study.csv")
    assert len(scores) == 2 * 3 * 2 * 2
    assert not scores.duplicated(["start_nz", "panel", "model", "horizon_hours"]).any()
    assert set(scores["horizon_hours"]) == set(HOURS)
    assert set(zip(scores["panel"], scores["model"])) == {
        (panel, model) for panel in ("UNI", "five_zones") for model in ("histgb", "mlp")
    }
    assert (scores.groupby("start_nz")["uni_scored_origins"].nunique() == 1).all()
    assert scores["uni_scored_origins"].gt(0).all()
    assert scores["rmse_mw"].ge(scores["mae_mw"]).all()


def test_pinned_five_zone_data_matches_source_and_retains_missing_values():
    panel, source_hash = read_panel(SNAPSHOT)
    scores = pd.read_csv(Path(__file__).resolve().parents[1] / "reports/regional_study.csv")
    assert scores["source_sha256"].unique().tolist() == [source_hash]
    assert list(panel) == list(REGIONS)
    assert len(panel) == 52_608
    assert panel.isna().sum().tolist() == [84, 67, 76, 87, 95]


def test_pinned_reader_rejects_tampering_before_reading_the_data(tmp_path):
    damaged = tmp_path / "damaged.csv.gz"
    damaged.write_bytes(b"truncated")
    damaged.with_suffix(".manifest.json").write_text(json.dumps({
        "schema": "emi-five-zone-demand-v1", "sha256": "0" * 64,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification"):
        read_panel(damaged)
