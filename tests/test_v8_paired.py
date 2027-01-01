import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT, ZONE
from src.v8 import paired


def targets(start, end):
    return pd.date_range(start, end, tz=ZONE, freq=SLOT, inclusive="left").tz_convert("UTC")


@pytest.mark.parametrize("start, end, n", [
    ("2026-04-03", "2026-04-11", 8*48+2),
    ("2026-09-25", "2026-10-03", 8*48-2),
])
def test_dst_is_contiguous_and_slot_weighted(start, end, n):
    t = targets(start, end)
    assert len(t) == n
    loss = np.zeros(n)
    loss[-48:] = 1
    result = paired.bounds(t, loss)
    assert result["dates"] == 8
    assert result["fixed_share_7d"] == 0 and result["fixed_share_14d"] == 1
    assert result["equal_date_mw"] == .125
    assert result["lo_14d"] == result["hi_14d"] == pytest.approx(48/n)


def test_gap_and_year_never_bridged_even_when_utc_year_differs():
    # Three contiguous six-day stretches. The second ends on 31 Dec local.
    t = targets("2025-12-19", "2025-12-25").append([
        targets("2025-12-26", "2026-01-01"),
        targets("2026-01-01", "2026-01-07")])
    y = np.repeat([0., 3., 6.], 6*48)
    result = paired.bounds(t, y)
    assert result["dates"] == 18 and result["fixed_share_7d"] == 1
    assert result["lo_7d"] == result["hi_7d"] == 3


def test_non_circular_truncated_draws_against_explicit_indices():
    t = targets("2025-04-01", "2025-04-20").delete([1, 15, 230, 444])
    short = targets("2025-04-22", "2025-04-23")[:3]
    idx = t.append(short)
    y = np.arange(len(idx), dtype=float) % 17
    dates = t.tz_convert(ZONE).normalize()
    daily = pd.Series(y[:-3], index=dates).groupby(level=0).agg(["sum", "size"])
    result = paired.bounds(idx, y)
    for span in (7, 14):
        rng = np.random.default_rng(80128)
        starts = rng.integers(20-span, size=(5000, (18+span)//span, 1))
        sampled = (starts+np.arange(span)).reshape(5000, -1)[:, :19]
        loss_sum = daily["sum"].to_numpy()[sampled].sum(1)+y[-3:].sum()
        slot_count = daily["size"].to_numpy()[sampled].sum(1)+3
        np.testing.assert_allclose([result[f"lo_{span}d"], result[f"hi_{span}d"]],
                                   np.quantile(loss_sum/slot_count, [.025, .975]))
        assert result[f"fixed_share_{span}d"] == pytest.approx(3/len(idx))


def test_precision_scenarios_are_repeatable_and_exclude_incomplete_weeks():
    t = targets("2026-02-01", "2026-03-09").append(targets("2026-04-01", "2026-04-08"))
    y = np.sin(np.arange(len(t))/40)
    table = paired.precision(t, y)
    assert table.gain_mw.tolist() == [0., .5, 1., 2.]
    assert (table.days == 275).all() and (table.blocks_available == 3).all()
    assert table.detectable_fraction.is_monotonic_increasing
    assert table.detectable_fraction.between(0., 1.).all()
    assert (table.half_width_mw > 0).all()
    pd.testing.assert_frame_equal(paired.precision(t, y), table)
    with pytest.raises(ValueError, match="no complete"):
        paired.precision(t[:48], y[:48])


def test_invalid_inputs():
    t = targets("2026-06-01", "2026-06-02")
    loss = np.zeros(len(t))
    for invalid in (t[::-1], t.append(t), t.tz_localize(None), t+SLOT/2, t[:0]):
        with pytest.raises(ValueError, match="UTC"):
            paired.bounds(invalid, np.zeros(len(invalid)))
    for values in (loss[:-1], loss[:, None], np.full(len(t), np.nan), pd.Series(loss)):
        with pytest.raises(ValueError):
            paired.bounds(t, values)
