"""Small offline checks for the synthetic oracle experiment, not field scoring."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, boundary
from src.models.registry import HISTORY
from src.v6 import now_replay as study


def series(n):
    start = boundary("2026-01-01")-(HISTORY+1)*SLOT
    idx = pd.date_range(start, periods=HISTORY+1+n+study.long_gap.LEAD, freq=SLOT)
    return pd.Series(1000.+np.arange(len(idx))/10, index=idx)


def test_common_origins_require_open_and_future_labels_and_every_gap():
    s = series(1)
    i = HISTORY+1
    assert study.origins(s).tolist() == [i]
    for slots in ([i-1], [i+12], [i-36-1], [i-8-1], range(50, 57),
                  i-1-336*np.arange(1, 5), i+12-336*np.arange(1, 5)):
        broken = s.copy()
        broken.iloc[list(slots)] = np.nan
        with pytest.raises(ValueError, match="No common"):
            study.origins(broken)
    s.iloc[50:56] = np.nan
    assert study.origins(s).tolist() == [i]


def test_paired_oracle_perturbations_never_change_baseline_or_issue_times(monkeypatch, tmp_path):
    monkeypatch.setenv("NZ_PILOT_DIR", str(tmp_path))
    s = series(80)
    expected = np.arange(HISTORY+1, HISTORY+81)
    current, future = s.to_numpy()[expected-1], s.to_numpy()[expected+12]
    prior, p50 = current-3., future+5.
    seen = {}

    def design(values, i, d):
        assert values is s
        np.testing.assert_array_equal(i, expected)
        return np.tile((current+10.)[:, None], (1, 5)), prior

    def adjust(model, d, point, proxy, base):
        np.testing.assert_array_equal(point, prior)
        np.testing.assert_array_equal(base, p50)
        seen.setdefault(d[0], []).append(proxy.copy())
        return base+proxy-current

    for module in (study.nowcast, study.long_gap):
        monkeypatch.setattr(module, "load", lambda: ("test-version", {}))
        monkeypatch.setattr(module, "design", design)
    monkeypatch.setattr(study.nowcast, "predict", lambda model, x, anchor: anchor)
    monkeypatch.setattr(study.nowcast, "adjust", adjust)
    monkeypatch.setattr(study.long_gap, "predict", lambda *a: np.column_stack([p50-2, p50, p50+2]))

    rows = study.replay(s)
    z = np.random.default_rng(study.SEED).standard_normal(len(expected))
    delta = np.abs(5+50*z)-5
    bounds = study.block_bounds(s.index[expected], delta)
    assert rows.tail_slots.tolist() == list(study.GAPS) == list(seen)
    for row in rows.itertuples():
        assert row.n == len(expected)
        np.testing.assert_allclose(seen[row.tail_slots],
                                   [current, current+50*z, current+100*z, current+100])
        np.testing.assert_allclose([row.prior_mae_mw, row.seasonal_mae_mw, row.prior_delta_mw,
                                    row.p50_mae_mw, row.oracle_mae_mw, row.bias100_mae_mw,
                                    row.noise50_delta_mw, row.noise50_low_mw, row.noise50_high_mw],
                                   [3, 10, -7, 5, 5, 105, delta.mean(), *bounds])
    assert not list(tmp_path.iterdir())
