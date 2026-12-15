"""Checks for the storage replay's chronology, physics and decision ledger."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.v5 import storage as s


@pytest.fixture(scope="module")
def node():
    panel = s.load_panel()
    return panel[panel.node == "OTA2201"].reset_index(drop=True)


def test_mature_profile_and_visible_information(node):
    base = s.inputs(node)
    end = base.iloc[0].last_history_utc
    assert end + s.HALF_HOUR + s.PRICE_MATURITY == base.issue_utc.iloc[0]
    change = node.copy()
    change.loc[change.target > end, "final"] = 9000.
    changed = s.inputs(change)
    for name in ("profile", "buffer"):
        np.testing.assert_array_equal(base[name].iloc[:48], changed[name].iloc[:48])
    # Same-day labels can change earnings and hindsight, but not executable decisions.
    before = pd.concat(s.dispatch(base.iloc[:48]))
    after = pd.concat(s.dispatch(changed.iloc[:48]))
    executable = before.policy != "oracle"
    np.testing.assert_array_equal(before[executable].soc_mwh, after[executable].soc_mwh)
    assert not np.allclose(before[executable].net_nzd, after[executable].net_nzd)


def test_rejects_inadmissible_archive(node):
    bad = node.copy()
    bad.loc[bad.index[-1], "run"] = bad.issue.iloc[-1]
    with pytest.raises(ValueError, match="unavailable"):
        s.inputs(bad)
    with pytest.raises(ValueError, match="history"):
        s.inputs(node.drop(index=node.index[-5]))


def test_later_forecasts_do_not_enter_current_action():
    plan = np.array([[50., 50., 100., 100., 70., 130.]])
    current = np.array([[10., 40., 90., 20., 40., 40.]])
    for buffer in ([0.], [10.]):
        full = s.solve(plan, current, buffer)
        for k in range(1, current.shape[1]):
            other = current.copy()
            other[:, k:] = 8000.
            np.testing.assert_array_equal(s.solve(plan, other, buffer)[:, :k], full[:, :k])


@pytest.mark.parametrize("prices", [[5., 7., 200.], [-15., -75., 100.], [55., 55., 55.]])
def test_bellman_matches_exhaustive_paths(prices):
    # Exhaust all feasible internal energy levels for a three-period battery day.
    paths = np.array([[a,b,0] for a in range(20) for b in range(min(a+19, 21)+1)])
    price = np.tile(prices, (len(paths), 1))
    best = s.settle(paths, price)["net_nzd"].sum(axis=1).max()
    solved = s.solve(price[:1], price[:1], [0.])
    assert s.settle(solved, price[:1])["net_nzd"].sum() == pytest.approx(best)
    if len(set(prices)) == 1:
        assert best == pytest.approx(0.)


def test_power_energy_and_terminal_constraints():
    for path in ([[20, 0]], [[19, 1]], [[-1, 0]], [[19, 24, 0]], [[81, 0]]):
        with pytest.raises(ValueError):
            s.settle(path, np.zeros_like(path))
    f = s.settle([[19, 0]], [[20., 200.]])
    assert f["charge_mwh"].sum() == pytest.approx(.5)
    assert f["discharge_mwh"].sum() == pytest.approx(.5*.95**2)
    assert f["net_nzd"].sum() == pytest.approx(.5*(.95**2*190-20))


def test_missing_signal_falls_back_to_profile(node):
    base = s.inputs(node).iloc[:48].copy()
    base["prss"] = np.nan
    base["missing_prss"] = True
    frame = pd.concat(s.dispatch(base))
    assert len(frame) == 48*len(s.POLICIES)
    np.testing.assert_allclose(frame[frame.policy=="prss"].soc_mwh,
                               frame[frame.policy=="profile"].soc_mwh)


def test_dispatch_archive_and_published_results(node):
    meta = json.loads((s.OUT/"v5_storage.json").read_text())
    archive = s.OUT/"v5_storage_dispatch.csv.gz"
    assert meta["source_sha256"] == hashlib.sha256(s.SNAPSHOT.read_bytes()).hexdigest()
    assert meta["ledger_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    stamps = ["target_utc", "issue_utc", "run_utc", "last_history_utc"]
    ledger = pd.read_csv(archive, parse_dates=stamps)
    assert len(ledger) == 52560*len(s.POLICIES)
    assert not ledger.duplicated(["node", "policy", "target_utc"]).any()
    assert ledger.target_utc.sub(ledger.issue_utc).eq(s.HORIZON).all()
    assert (ledger.last_history_utc + s.HALF_HOUR + s.PRICE_MATURITY <= ledger.issue_utc).all()
    available = ledger[~ledger.missing_prss]
    assert (available.run_utc + pd.Timedelta(minutes=s.LAG_MINUTES) <= available.issue_utc).all()
    assert ledger.charge_mwh.between(0, .5).all() and ledger.discharge_mwh.between(0, .5).all()
    assert ledger.charge_mwh.mul(ledger.discharge_mwh).eq(0).all()
    assert ledger.soc_mwh.between(0, 2).all()
    daily_group = ledger.groupby(["node", "date", "policy"])
    assert daily_group.soc_mwh.last().eq(0).all()
    delta = ledger.charge_mwh*s.EFFICIENCY-ledger.discharge_mwh/s.EFFICIENCY
    np.testing.assert_allclose(ledger.soc_mwh-daily_group.soc_mwh.shift(fill_value=0),
                               delta, atol=1e-8)
    np.testing.assert_allclose(ledger.net_nzd, ledger.final*(ledger.discharge_mwh-ledger.charge_mwh)
                               - s.WEAR*ledger.discharge_mwh, atol=1e-7)
    daily = s.daily_results(ledger)
    assert len(daily) == 365*3*len(s.POLICIES)
    assert set(daily.slots) == {46, 48, 50}
    assert daily.groupby(["node", "policy"]).missing_prss.sum().eq(21).all()
    pd.testing.assert_frame_equal(daily, pd.read_csv(s.OUT/"v5_storage_daily.csv"), atol=2e-8)
    scores = pd.read_csv(s.OUT/"v5_storage.csv", dtype={"rank":"Int64"})
    pd.testing.assert_frame_equal(s.summarize(daily), scores, atol=1e-6)
    # Re-solve both clock changes, not just accounting totals.
    sample = s.inputs(node)
    sample = sample[sample.slots != 48]
    rebuilt = pd.concat(s.dispatch(sample)).sort_values(["target_utc", "policy"])
    stored = ledger[(ledger.node=="OTA2201") & ledger.date.isin(sample.date)]
    np.testing.assert_allclose(stored.soc_mwh, rebuilt.soc_mwh)
