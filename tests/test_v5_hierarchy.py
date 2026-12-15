"""Audit the actual five-zone replay without network or a full refit."""
import json

import numpy as np
import pandas as pd
import pytest

from src.v5 import hierarchy as h
from src.v5 import hierarchy_audit as audit


def test_parent_sums_keep_missing_children():
    idx = pd.date_range("2026-01-01", periods=2, freq=h.SLOT, tz="UTC")
    zones = pd.DataFrame([[10, 20, 30, 40, 50], [np.nan, 20, 30, 40, 50]],
                         index=idx, columns=h.REGIONS)
    values = h.aggregate(zones)
    assert values.iloc[0].tolist() == [150, 60, 90, 10, 20, 30, 40, 50]
    assert np.isnan(values.TOTAL.iloc[1]) and np.isnan(values.NI.iloc[1])
    assert values.SI.iloc[1] == 90


def test_projection_preserves_coherent_inputs_and_rejects_singular_sample():
    rng = np.random.default_rng(101)
    errors = rng.normal(0, 10, (128, len(h.NODES)))
    mapping, shrinkage = h.projection(errors)
    assert 0 <= shrinkage <= 1
    np.testing.assert_allclose(mapping @ h.S, np.eye(5), atol=1e-10)
    errors[:, 2] = 0
    with pytest.raises(ValueError, match="Constant"):
        h.projection(errors)


@pytest.mark.parametrize("delay", h.DELAYS)
def test_chronology_and_hidden_tail(delay):
    panel = h.aggregate(h.read_zones())
    fit, cal, test = h.partitions(panel, delay)
    assert panel.index[fit[-1] + h.LEAD] + h.SLOT + h.BUFFER <= panel.index[cal[0]]
    assert panel.index[cal[-1] + h.LEAD] + h.SLOT + h.BUFFER <= panel.index[test[0]]
    assert panel.index[test + h.LEAD].equals(audit.GRID)
    i = test[0]
    altered = panel.UNI.copy()
    altered.iloc[i-delay:] += 10000
    # Includes the whole withheld tail and all future targets.
    pd.testing.assert_frame_equal(h.design(altered, i, h.LEAD, delay),
                                  h.design(panel.UNI, i, h.LEAD, delay))
    with pytest.raises(ValueError, match="Unsupported"):
        h.partitions(panel, 0)


def test_national_observation_not_treated_as_an_exact_sum():
    expected = json.loads(audit.AUDIT.read_text())
    for key, measures in audit.audit().items():
        assert measures == pytest.approx(expected[key], abs=1e-9)
    assert 0 < expected["zone_sum_minus_nz"]["max_abs_mw"] <= 6


def test_replay_all_nodes_and_paired_scores():
    meta = json.loads(h.RECORD.read_text())
    for path in (h.SNAPSHOT, h.PANEL_2026, h.ROWS):
        assert meta["sha256"][path.name] == h.file_hash(path)
    frame = pd.read_csv(h.ROWS, parse_dates=["issue_utc", "target_start_utc"])
    actual = h.aggregate(h.read_zones()).loc[audit.GRID]
    assert len(frame) == len(audit.GRID)*len(h.DELAYS)*len(h.NODES)
    for d in h.DELAYS:
        rows = frame[frame.delay_slots == d]
        wide = rows.pivot(index="target_start_utc", columns="node", values="actual_mw")
        assert wide.index.equals(audit.GRID)
        np.testing.assert_allclose(wide[list(h.NODES)], actual, atol=1e-7, rtol=0)
        direct = rows.pivot(index="issue_utc", columns="node", values="independent_mw")
        mint = rows.pivot(index="issue_utc", columns="node", values="mint_mw")
        weights = next(v["leaf_projection"] for v in meta["scenarios"] if v["delay_slots"] == d)
        expected = direct[list(h.NODES)].to_numpy() @ np.asarray(weights).T @ h.S.T
        np.testing.assert_allclose(mint[list(h.NODES)], expected, atol=1e-7, rtol=0)
        leaves = rows.node.isin(h.REGIONS)
        np.testing.assert_allclose(rows.bottom_up_mw[leaves], rows.independent_mw[leaves])
    metrics, checks = h.score(frame)
    pd.testing.assert_frame_equal(metrics, pd.read_csv(h.METRICS), atol=1e-6, rtol=0)
    pd.testing.assert_frame_equal(checks, pd.read_csv(h.CHECKS), atol=1e-6, rtol=0)
