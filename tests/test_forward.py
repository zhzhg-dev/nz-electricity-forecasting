"""Guard evaluation boundaries, rolling maturity and paired resampling."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary, calibration_quantile
from src.models.forward import block_bounds, neural_weight, rolling_radius


@pytest.mark.parametrize("lead", [1, 2, 12, 48])
def test_calibration_uses_only_labels_already_observed_at_issue(lead):
    issue = pd.date_range("2026-03-12", periods=1650, freq=SLOT, tz="UTC").delete([43, 1200])
    ends = issue + (lead + 1) * SLOT
    errors = np.arange(len(issue), dtype=float) - 200
    scales = 10 + np.arange(len(issue)) % 3
    radius, n = rolling_radius(issue, ends, errors, scales)
    assert np.isnan(radius[0])
    for i in (650, 1450, 1620):
        mature = (ends <= issue[i]) & (ends > issue[i] - pd.Timedelta(days=28))
        assert n[i] == mature.sum()
        assert radius[i] == pytest.approx(
            scales[i] * calibration_quantile(np.abs(errors[mature] / scales[mature]))
        )
    altered = np.where(ends > issue[1450], 1e6, errors)
    updated, _ = rolling_radius(issue, ends, altered, scales)
    np.testing.assert_allclose(radius[:1451], updated[:1451])


def test_weight_selection_purges_unfinished_targets_and_prefers_tree_on_ties():
    t = boundary("2025-12-01")
    data = pd.DataFrame({"issue_utc": [t - 3*SLOT, t - 2*SLOT, t],
                         "target_end_utc": [t, t + SLOT, t + 3*SLOT],
                         "actual_mw": [7., 1000., 1000.], "tree_mw": 0., "neural_mw": 10.})
    assert neural_weight(data) == .7
    data["tree_mw"] = 10.
    assert neural_weight(data) == 0.


def test_paired_day_bootstrap_constant_difference():
    index = pd.date_range(boundary("2026-04-01"), boundary("2026-05-01"), freq=SLOT, inclusive="left")
    np.testing.assert_allclose(block_bounds(index, np.full(len(index), -1.5)), [-1.5, -1.5])
