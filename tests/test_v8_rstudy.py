"""H4 score semantics, input integrity and public table reconciliation."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.registry import digest
from src.v8 import rmetrics, rstudy

ROOT = PATHS.reports/"v8r"


def read(name):
    return pd.read_csv(ROOT/(name+".csv"))


def test_no_positives_no_invented_skill_and_bin_endpoints():
    p = np.array([0., .049, .05, .10, .20, .4, .6, .8, 1.])
    y = np.zeros(len(p), bool)
    score = rmetrics._probability(y, p)
    assert score["brier"] == pytest.approx(np.mean(p**2))
    assert np.isnan(score["pr_auc"]) and np.isnan(score["average_precision"])
    assert np.isnan(rmetrics._probability(y[:0], p[:0])["brier"])
    bins = list(rmetrics._reliability(y, p))
    assert [row["n"] for row in bins] == [2, 1, 1, 1, 1, 1, 2]


def test_event_bootstrap_counts_episodes_not_slots():
    dates = pd.date_range("2025-08-01", periods=48*42, freq="30min", tz="UTC")
    starts = np.zeros(len(dates), dtype=int)
    starts[::97] = 1
    out = rmetrics._start_uncertainty(dates, starts, -starts)
    assert out["lo_7d"] == out["hi_14d"] == -1.
    empty = rmetrics._start_uncertainty(dates, starts*0, starts*0)
    assert empty["valid_7d"] == 0 and np.isnan(empty["lo_14d"])


def test_public_results_match_manifest_and_design():
    meta = json.loads((ROOT/"manifest.json").read_bytes())
    plan = json.loads((PATHS.root/"docs/v8/experiments.json").read_bytes())
    assert meta["inputs"] == rstudy.inputs()
    assert meta["release"] == "hold"
    assert meta["alarm"] == plan["operating_points"]["alert"] == .2
    assert meta["threshold_mw"] == plan["operating_points"]["high_mw"] == 1836
    assert set(meta["tables"]) == {n+".csv" for n in (
        "point_folds", "risk_folds", "points", "warnings", "coverage", "decision",
        "contrasts", "events", "probabilities", "reliability")}
    for name, sha in meta["tables"].items():
        assert digest((ROOT/name).read_bytes().replace(b"\r\n", b"\n")) == sha


def test_all_training_and_feedback_pools_are_mature():
    for name in ("point_folds", "risk_folds"):
        table = read(name)
        cutoff = pd.to_datetime(table.cutoff_utc, utc=True)
        assert len(table) == cutoff.nunique() == 35
        assert table.scheduled.sum() == 51108
        for key in (c for c in table if c.endswith("_end_utc")):
            last = pd.to_datetime(table[key], utc=True)
            assert (last.isna() | (last+pd.Timedelta(days=7) <= cutoff)).all()
    for pool in ("train", "cal", "weather"):
        assert table[pool+"_ready"].equals(
            (table[pool+"_positive"] >= 100) & (table[pool+"_negative"] >= 100)
            & (table[pool+"_positive_days"] >= 20))
    assert (table.r2_n <= table.raw_n).all()
    assert (table.platt_n <= table.raw_n).all()
    assert (table.loc[~table.weather_ready, "r2_n"] == 0).all()


def test_months_bins_and_alert_costs_reconcile():
    cov = read("coverage").set_index("period")
    assert cov.loc["all", ["scheduled", "n", "high_n"]].tolist() == [32040, 32026, 1604]
    probabilities = read("probabilities")
    bins = read("reliability").groupby(["period", "model"])
    for model, frame in probabilities.groupby("model"):
        monthly = frame.loc[frame.period.str.contains("-")]
        assert len(monthly) == 22
        assert monthly.pr_auc.isna().equals(monthly.high_n.eq(0))
        assert np.average(monthly.brier, weights=monthly.n) == pytest.approx(
            frame.loc[frame.period == "all", "brier"].item(), abs=2e-10)
        for row in frame.itertuples():
            group = bins.get_group((row.period, model))
            assert group.n.sum() == row.n == cov.loc[row.period, "n"]
            assert group.high_n.sum() == row.high_n
    alerts = read("warnings")
    assert (alerts.loss_4to1 == alerts.false+4*alerts.missed).all()
    assert (alerts.exact <= alerts.caught).all() and (alerts.loose <= alerts.starts).all()
    assert alerts.slot_recall.isna().equals(alerts.high_n.eq(0))
    for _, group in alerts.groupby(["model", "threshold"]):
        months = group[group.period.str.contains("-")]
        overall = group[group.period == "all"].iloc[0]
        assert overall.starts == 278
        for key in ("caught", "exact", "loose", "missed", "false", "starts"):
            assert months[key].sum() == overall[key]


def test_net_coverage_corresponds_to_pairwise_switches():
    alerts = read("warnings")
    by_key = alerts[alerts.threshold == .2].set_index(["period", "model"])
    for row in read("events").itertuples():
        cand, ref = row.contrast.split("-")
        net = by_key.loc[(row.period, cand), row.metric]-by_key.loc[(row.period, ref), row.metric]
        assert net == row.recovered-row.lost
        assert row.delta == pytest.approx(net/row.starts, abs=1e-9)
    assert not read("decision").passed.all()
