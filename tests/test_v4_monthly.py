"""The monthly combiner must never see the scoring month's or embargoed labels."""
import numpy as np
import pandas as pd
import pytest

from src.models.demand_v2 import SLOT
from src.v4.monthly import BUFFER, EXPERTS, MONTHS, OUT, WINDOW, fold, panel


def synthetic():
    origin, stop = MONTHS[:2]
    idx = pd.date_range(origin - WINDOW - BUFFER - 24 * SLOT, stop, freq=SLOT)
    rng = np.random.default_rng(51)
    y = rng.normal(1300., 100., len(idx))
    return pd.DataFrame({
        "issue_utc": idx, "target_start_utc": idx + 12 * SLOT,
        "target_end_utc": idx + 13 * SLOT, "actual_mw": y,
        "horizon_hours": 6., "delay_slots": 5,
        **{name: y + rng.normal(0., 50., len(idx)) for name in EXPERTS.values()},
    })


def test_monthly_cutoff_uses_end_not_issue_and_excludes_old_and_embargoed_data():
    origin, stop = MONTHS[:2]
    frame = panel(synthetic())
    first, losses = fold(frame, origin, stop)
    cutoff = origin - BUFFER
    outside = (frame.target_end_utc > cutoff) | (frame.target_end_utc <= cutoff - WINDOW)
    frame.loc[outside, "actual_mw"] += 5000.
    frame.loc[outside, "p50"] += 300.
    changed, altered = fold(frame, origin, stop)
    assert not losses.equals(altered)
    for name in EXPERTS:
        assert first["weight_" + name] == changed["weight_" + name]
    assert first["last_target_end_utc"] == cutoff
    assert first["first_target_end_utc"] == cutoff - WINDOW + SLOT
    with pytest.raises(ValueError, match="complete"):
        fold(frame[frame.target_end_utc != cutoff], origin, stop)


def test_monthly_rejects_duplicate_or_backdated_targets():
    frame = synthetic()
    with pytest.raises(ValueError, match="Misaligned"):
        panel(pd.concat([frame, frame.iloc[:1]]))
    frame.loc[0, "target_end_utc"] -= SLOT
    with pytest.raises(ValueError, match="Misaligned"):
        panel(frame)


def test_monthly_folds_cover_full_windows_and_reconcile_pooled_scores():
    dates = ["origin_utc", "stop_exclusive_utc", "first_target_end_utc", "last_target_end_utc"]
    folds = pd.read_csv(OUT / "v4_monthly_folds.csv", parse_dates=dates)
    by = ["horizon_hours", "delay_slots"]
    summary = pd.read_csv(OUT / "v4_monthly.csv").set_index(by, verify_integrity=True)
    groups = folds.groupby(by)
    assert set(groups.groups) == set(summary.index) and len(summary) == 16
    assert (folds.last_target_end_utc == folds.origin_utc - BUFFER).all()
    assert (folds.first_target_end_utc == folds.last_target_end_utc - WINDOW + SLOT).all()
    assert (folds.train_n == WINDOW / SLOT).all()
    weights = folds.filter(regex="^weight_")
    assert (weights >= 0).all(axis=None)
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-9, rtol=0)
    for key, part in groups:
        assert pd.DatetimeIndex(part.origin_utc).equals(MONTHS[:-1])
        assert pd.DatetimeIndex(part.stop_exclusive_utc).equals(MONTHS[1:])
        row = summary.loc[key]
        assert row.n == part.n.sum()
        for name in (*EXPERTS, "stack"):
            col = name + "_mae"
            assert row[col] == pytest.approx(np.average(part[col], weights=part.n), abs=1e-8)
            if name != "stack":
                assert row[name + "_delta"] == pytest.approx(row.stack_mae - row[col], abs=1e-8)
