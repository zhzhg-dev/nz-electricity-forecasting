"""Contract tests for the historical delayed-feedback peak probability mix."""
import json

import numpy as np
import pandas as pd
import pytest

from src.v6 import mix as m


@pytest.fixture(scope="module")
def ledger():
    return m.mix(m.panel())


def test_archives_replay_and_mature_ages(ledger):
    dates = ["issue_utc", "target_start_utc", "cutoff_utc", "fit_utc", "latest_mature_end_utc"]
    saved = pd.read_csv(m.CASES, parse_dates=dates, float_precision="round_trip")
    pd.testing.assert_frame_equal(ledger, saved, check_dtype=False)
    meta = json.loads(m.RECORD.read_bytes())
    for path in (m.PRIMARY, m.weather.CASES, m.CASES):
        assert m.digest(path.read_bytes()) == meta["sha256"][path.name]
    assert len(ledger) == 16008 and ledger.high.sum() == 838 and ledger.start.sum() == 141
    assert (ledger.fit_utc <= ledger.cutoff_utc).all()
    mature = ledger.mature_n > 0
    assert ledger.latest_mature_end_utc.isna().equals(~mature)
    assert (ledger.latest_mature_end_utc[mature]+pd.Timedelta(days=7) <= ledger.fit_utc[mature]).all()
    weights = ledger[m.WEIGHTS]
    np.testing.assert_allclose(weights[~mature], 1/3)
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    assert (weights >= .1/3).all().all()
    daily = ledger.issue_utc.dt.tz_convert(m.ZONE).dt.normalize()
    assert {46, 50}.issubset(set(daily.value_counts()))
    assert (weights.groupby(daily).nunique() == 1).all().all()


@pytest.mark.parametrize("day", ["2026-01-09", "2026-04-06", "2026-07-10", "2026-09-28", "2026-11-10"])
def test_independent_batch_reference_and_dropped_expired_slots(ledger, day):
    issued = m.boundary(day)
    cutoff = issued - pd.Timedelta(minutes=5)
    row = ledger[ledger.issue_utc == issued].iloc[0]
    available = ledger.target_start_utc + pd.Timedelta(days=7, minutes=30)
    fit = ledger[(available <= cutoff) & (available > cutoff-pd.Timedelta(days=60))]
    assert row.mature_n == len(fit)
    assert row.fit_utc == cutoff
    raw = np.exp(-2 * np.sum((fit[m.RISKS].to_numpy() - fit.high.to_numpy()[:, None])**2, axis=0))
    expected = .9*raw/raw.sum() + .1/3
    np.testing.assert_allclose(row[m.WEIGHTS].to_numpy(float), expected, rtol=1e-9)
    assert row.risk_dynamic == pytest.approx(row[m.RISKS].to_numpy(float) @ expected)


def test_poison_not_yet_matured_labels_and_future_risks(ledger):
    cutoff = m.boundary("2026-06-15") - pd.Timedelta(minutes=5)
    poisoned = ledger.copy()
    unseen = ledger.target_start_utc + m.SLOT + pd.Timedelta(days=7) > cutoff
    poisoned.loc[unseen, "actual_mw"] = np.where(ledger.high[unseen], 0., 9999.)
    poisoned.loc[unseen, ["start", "high"]] = False
    future = ledger.fit_utc > cutoff
    poisoned.loc[future, m.RISKS] = [1., 0., 1.]
    result = m.mix(poisoned)
    cols = m.WEIGHTS+["risk_dynamic", "risk_equal"]
    pd.testing.assert_frame_equal(result.loc[~future, cols], ledger.loc[~future, cols])
    assert not result.loc[future, m.WEIGHTS].equals(ledger.loc[future, m.WEIGHTS])


def test_bad_panels_rejected(ledger):
    data = ledger.iloc[:50].copy()
    for bad in (data.iloc[::-1], pd.concat([data, data.iloc[-1:]]),
                data.assign(target_start_utc=data.target_start_utc+m.SLOT),
                data.assign(cutoff_utc=data.issue_utc), data.assign(risk_v4=np.nan),
                data.assign(risk_profile=1.1), data.assign(actual_mw=np.inf)):
        with pytest.raises(ValueError):
            m.mix(bad)


def test_scores_cost_starts_and_reliability_tie_out(ledger):
    scores, bins = m.score(ledger)
    for file, expected in ((m.SCORES, scores), (m.BINS, bins)):
        pd.testing.assert_frame_equal(expected, pd.read_csv(file), check_dtype=False)
    keys = ["period", "model"]
    counts = bins.groupby(keys)[["n", "high_n"]].sum()
    pd.testing.assert_frame_equal(counts, scores.set_index(keys)[counts.columns].sort_index())
    assert (scores.alerts == scores.tp+scores.fp).all()
    assert (scores.loss == scores.fp+4*scores.fn).all()
    assert (scores.missed+scores.caught == scores.starts).all()
    assert scores.loc[scores.period.str.startswith("Winter"), "starts"].eq(121).all()
    dynamic = scores.loc[scores.model == "dynamic"].iloc[0]
    assert dynamic.loss == 627 and dynamic.caught == 121
    assert dynamic.brier_lo < 0 < dynamic.brier_hi
    assert dynamic.loss_lo_1k < 0 < dynamic.loss_hi_1k
    assert ((ledger.risk_weather >= .2) != (ledger.risk_dynamic >= .2)).sum() == 20
