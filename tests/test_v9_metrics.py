"""Exercise V9's complete calendar, including missed, unknown and low-support rows."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.v8 import qmetrics
from src.v9 import metrics


@pytest.fixture
def panel():
    issue = qmetrics._schedule()
    frame = pd.DataFrame(dict(target_utc=issue+12*SLOT, label=0., fitted=True,
                              raw=.1, edge=.1, linear=.1, tree=.1), index=issue)
    for m in metrics.MODELS:
        frame[m + "_alert"] = False
    return frame


def test_complete_policies_periods_and_unknowns(panel):
    start = boundary("2026-06-01") - 12*SLOT
    second = start + 6*SLOT
    panel.loc[[start, second], "label"] = 1.
    panel.loc[second, "fitted"] = False
    panel.loc[start, "baseline_alert"] = True
    panel.loc[[start-SLOT, second, second+3*SLOT], "tree_alert"] = True
    panel.loc[second+3*SLOT, "label"] = np.nan
    panel.loc[start, "tree"] = .9
    tables = metrics.evaluate(panel)
    alerts = tables["alerts"].set_index(["period", "model"])
    assert len(alerts) == 2*13*5
    assert set(alerts.index.get_level_values("period")).isdisjoint({"all", "winter"})
    tree = alerts.loc["2026", "tree"]
    assert tree.days == 334 and tree.starts == 2
    assert (tree.tp, tree.fp, tree.missed, tree.alerts, tree.unknown_alerts) == (1, 1, 1, 3, 1)
    assert tree.precision == tree.recall == tree.f1 == .5
    assert tree.false_per_100_days == pytest.approx(100/334)
    assert (tree.fitted_starts, tree.fitted_tp, tree.fitted_fp) == (1, 0, 1)
    assert tree.false_per_10000_slots == pytest.approx(10000/tree.n)
    assert tables["vs_raw"].set_index(["period","model"]).loc[("2026", "tree"), "recovered"] == 1
    assert alerts.loc[("2026-05", "tree"), "fp"] == 1
    for period in ("2026-06", "2026_winter"):
        assert alerts.loc[(period, "tree"), "loose_hits"] == 2
        assert alerts.loc[(period, "tree"), "tp"] == 1
    assert np.isnan(alerts.loc[("2026-07", "baseline"), "recall"])
    scores = tables["scores"].set_index(["period", "model"])
    assert scores.loc[("2026", "tree"), "starts"] == 2
    assert scores.loc[("2026", "tree"), "fitted_starts"] == 1
    assert scores.loc[("2026", "tree"), "fitted_average_precision"] == 1.
    assert np.isnan(scores.loc[("2026", "edge"), "brier"])
    assert np.isnan(scores.loc[("2026", "raw"), "brier"])
    assert np.isnan(scores.loc[("2026-07", "tree"), "average_precision"])
    assert scores.loc[("2026-07", "tree"), "brier"] == pytest.approx(.01)
    changes = tables["contrasts"].set_index(["period", "model"])
    assert len(changes) == 8
    c = changes.loc["2026", "tree"]
    assert c.recovered == c.lost == 1 and c.recall_delta == 0.
    assert c.fp_delta == 1 and c.false_per_100_days_delta == pytest.approx(100/334)
    for span in (7, 14):
        assert 0 < c[f"recall_valid_{span}d"] < 5000
        assert c[f"fp100_valid_{span}d"] == 5000
        assert changes.loc[("2025", "tree"), f"recall_valid_{span}d"] == 0
        assert np.isnan(changes.loc[("2025", "tree"), f"recall_lo_{span}d"])


def test_nearest_unused_pulse_inclusive_and_respects_gaps():
    t = pd.date_range(boundary("2026-03-01"), periods=8, freq=SLOT).delete(6)
    starts = np.array([False, False, True, True, False, True, True])
    sent = np.array([True, True, False, True, False, False, False])
    # At 2 use 1, at 3 use 3. Pulse 0 is now too old; no double counting.
    assert metrics._loose(t, starts, sent).tolist() == [False, False, True, True, False, False, False]
    sent[:] = False
    sent[[0, 5]] = True
    starts[5] = False
    assert metrics._loose(t, starts, sent).tolist() == [False, False, True, False, False, False, False]


def test_daily_denominator_excludes_unobserved_dates():
    t = pd.date_range(boundary("2026-01-01"), periods=96, freq=SLOT)
    t = t[:2].append(t[-1:])
    no = np.zeros(len(t), dtype=bool)
    out = metrics._contrast(t, no, no, np.array([True, True, True]))
    assert out["days"] == 2
    assert out["fp100_lo_7d"] == out["fp100_hi_14d"] == 150.
    assert np.isnan(out["recall_delta"])


def test_audit_rejects_shrunken_grids_or_bad_values(panel):
    with pytest.raises(ValueError, match="complete"):
        metrics.evaluate(panel.iloc[1:])
    with pytest.raises(ValueError, match="binary"):
        metrics.evaluate(panel.assign(label=-1.))
    with pytest.raises(ValueError, match="flag"):
        metrics.evaluate(panel.assign(edge_alert=1))
    with pytest.raises(ValueError, match="scores"):
        metrics.evaluate(panel.assign(linear=1.01))
