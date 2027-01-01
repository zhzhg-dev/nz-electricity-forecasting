"""No downloads. Controlled feedback pools and a complete two-year Q101 panel."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE, boundary
from src.v8 import qintervals as qi


def _frame():
    idx = qi.qmetrics._schedule()
    return pd.DataFrame(dict(target_utc=idx+12*SLOT, actual_mw=1040., fitted=True,
                             Q101_p05=990., Q101_p50=1000., Q101_p95=1010.), index=idx)


def test_calibration_feedback_cutoff_and_group_fallback():
    frame = _frame()
    start = boundary("2025-04-01")
    # End at local midnight seven days earlier is still five minutes too recent.
    first_late = start-pd.Timedelta(days=7)-13*SLOT
    panel = frame.loc[first_late-96*SLOT:start].copy()
    panel.loc[start, ["Q101_p05", "Q101_p50", "Q101_p95"]] = [1600., 1652.4, 1700.]
    panel.loc[first_late:, "actual_mw"] = 9999.
    out, state = qi._calibrate(panel)
    assert state["I2"][-1] == "fallback"
    assert out["I1"][-1].tolist() == [1570., 1652.4, 1730.]
    assert out["I2"][-1].tolist() == [1600., 1652.4, 1730.]
    assert np.array_equal(out["I1"][-1], out["I3"][-1])
    panel.loc[panel.index[0], "actual_mw"] = np.nan
    out, state = qi._calibrate(panel)
    for model in ("I1", "I2", "I3"):
        assert state[model][-1] == "cold"
        assert np.array_equal(out[model][-1], out["I0"][-1])
    assert qi._radius(np.arange(96), 95) == 92


def test_interval_scores_and_calendar():
    frame = _frame()
    frame.loc[frame.index.tz_convert(ZONE).year == 2026, "actual_mw"] = 1000.
    # A fallback point, not a forecast interval.
    t = boundary("2025-04-01")
    frame.loc[t, "fitted"] = False
    frame.loc[t, ["Q101_p05", "Q101_p95"]] = np.nan
    result = qi.evaluate(frame)
    scores = result["interval_scores"].query("period == '2025' and stratum == 'all'")
    raw = scores.set_index("model").loc["I0"]
    assert raw.scheduled == 11700 and raw.n == raw.issued == 11699
    assert raw.first_target_nz == (t+13*SLOT).tz_convert(ZONE)
    assert raw.interval_score == 620 and raw.upper_miss_rate == 1
    table = result["interval_contrasts"].query("stratum == 'all'").set_index("period")
    assert table.loc["2025", "delta_mw"] == -30
    assert table.loc["2026", "delta_mw"] == 0
    assert table.loc["2025", "hi_14d"] == table.loc["2025", "lo_7d"] == -30
    assert table.loc["all", "gain_fraction"] > .02
    gates = result["interval_decision"].query("period == 'all'").set_index("rule")
    assert gates.loc["worst_month_coverage", "eligible_months"] == 16
    assert not gates.loc["coverage_max", "passed"]
    frame.loc[t, "fitted"] = True
    with pytest.raises(ValueError, match="invalid Q101 intervals"):
        qi.evaluate(frame)


def test_short_month_diagnostic_only():
    contrasts = pd.DataFrame([
        dict(period=p, stratum="all", n=n, coverage=cover, reference_coverage=.89,
             first_target_nz=None, last_target_nz=None, gain_fraction=.02, width_ratio=1.03)
        for p, n, cover in (("all", 1499, .90), ("2025", 999, .90), ("2026", 500, .90),
                            ("2025-04", 499, .1), ("2025-05", 500, .89), ("2026-04", 500, .88))
    ])
    rules = qi._decision(contrasts).query("rule == 'worst_month_coverage'").set_index("period")
    assert rules.loc["2025", "passed"] and not rules.loc["all", "passed"]
    assert rules.loc["all", "worst_month"] == "2026-04"
