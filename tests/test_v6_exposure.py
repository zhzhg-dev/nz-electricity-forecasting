"""Coverage, price/energy units, temporal independence and replay evidence."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from src.v6 import exposure as study


def fixture():
    issue = pd.date_range("2026-07-10", tz="UTC", periods=3, freq="30min")
    starts = issue + pd.Timedelta(hours=6)
    data = pd.DataFrame(dict(issue_utc=issue, target_start_utc=starts, actual_mw=[100.,100.,100.]))
    for method in study.MODELS:
        data[method+"_mw"] = [120.,80.,120.]
    prices = pd.DataFrame(dict(target=starts, node=study.NODE, final=[-50.,0.,100.]))
    return data, prices


def test_absolute_not_signed_prices_no_netting():
    frame, prices = fixture()
    prices["prss"] = np.nan  # No requirement for a PRSS price forecast
    result = study.settle(frame, prices.iloc[::-1])
    # +-20 MW -> +-0.1 MWh scaled exposure. Negative and positive prices both count.
    assert result.weather_nzd.tolist() == [5.,0.,10.]
    assert result.top_1pct.tolist() == [False,False,True]
    row = study.summary(result, frame).iloc[0]
    assert row.net_mwh == pytest.approx(.1)
    assert row.abs_mwh == pytest.approx(.3)
    assert row.nzd_per_mwh == pytest.approx(10.)
    assert row.top_1pct_share == pytest.approx(2/3)
    assert row.delta_vs_dry_nzd == row.lo_nzd == row.hi_nzd == 0


def test_partial_coverage_and_no_other_node_substitution():
    frame, prices = fixture()
    other = prices.assign(node="HAY2201",final=999.)
    prices.loc[0,"final"] = np.nan
    prices = pd.concat([prices.iloc[:2], other])
    result = study.settle(frame, prices)
    assert len(result) == 1
    assert result.target_start_utc.iat[0] == frame.target_start_utc.iat[1]
    assert result.weather_nzd.iat[0] == 0
    row = study.summary(result, frame).iloc[0]
    assert row.matched == 1 and row.scheduled == 3


def test_changed_settlement_cannot_change_load_forecast():
    frame, prices = fixture()
    base = study.settle(frame, prices)
    prices.loc[1,"final"] = 9999.
    changed = study.settle(frame, prices)
    for col in [study.ISSUE,study.TARGET,"actual_mw",*[m+"_mw" for m in study.MODELS]]:
        pd.testing.assert_series_equal(changed[col],base[col])
    assert changed.weather_nzd.iat[1] > 0
    assert (changed.weather_nzd != base.weather_nzd).sum() == 1


def test_reject_nonunique_or_misaligned_keys():
    frame, prices = fixture()
    with pytest.raises(ValueError, match="unique UTC"):
        study.settle(frame, pd.concat([prices,prices.iloc[:1]]))
    with pytest.raises(ValueError, match="unique UTC"):
        study.settle(pd.concat([frame,frame.iloc[:1]]), prices)
    with pytest.raises(ValueError, match="unique UTC"):
        study.settle(frame, prices.assign(target=prices.target.dt.tz_localize(None)))
    with pytest.raises(ValueError, match="unique UTC"):
        study.settle(frame, prices.assign(target=prices.target+pd.Timedelta(minutes=1)))
    with pytest.raises(ValueError, match="six-hour"):
        study.settle(frame.assign(issue_utc=frame.issue_utc-pd.Timedelta(minutes=30)),prices)
    with pytest.raises(ValueError, match="MW"):
        study.settle(frame.assign(v4_mw=np.nan), prices)


def test_entire_replay_matches_rebuilt_ledgers():
    data = study.forecasts()
    panel = study.load_panel(study.PRICES, study.PATHS.root / study.MANIFEST)
    ledger = study.settle(data, panel)
    stored = pd.read_csv(study.LEDGER, parse_dates=[study.ISSUE,study.TARGET])
    pd.testing.assert_frame_equal(stored, ledger, atol=1e-8, rtol=1e-10)
    scores = study.summary(ledger,data)
    pd.testing.assert_frame_equal(pd.read_csv(study.SCORES),scores,atol=1e-8,rtol=1e-10)
    assert len(data) == len(stored) == 16008
    assert len(ledger.loc[study._winter(ledger)]) == 4416
    assert stored.top_1pct.sum() == 161
    assert scores.loc[scores.model=="dry","delta_vs_dry_nzd"].eq(0).all()
    assert set(scores.model) == set(study.MODELS)
    meta = json.loads(study.META.read_bytes())
    for f in (study.LEDGER,study.benchmark.PRIMARY,study.weather.CASES,study.PRICES):
        assert meta["sha256"][f.name] == sha256(f.read_bytes()).hexdigest()
