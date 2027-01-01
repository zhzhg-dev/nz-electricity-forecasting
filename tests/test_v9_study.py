"""Enforce the onset clock, frozen decision rules and public report integrity."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.demand_v2 import SLOT, ZONE
from src.v7 import years
from src.v8 import qmetrics
from src.v9 import metrics, study


def test_onset_requires_two_real_observations_even_before_schedule():
    issues = pd.date_range("2025-01-31", periods=6, freq=SLOT, tz="UTC")
    targets = issues+12*SLOT
    demand = pd.Series([1835., 1836., 1900., np.nan, 1600., 1836., 1600.],
                       index=targets.insert(0, targets[0]-SLOT))
    frame = pd.DataFrame(dict(target_utc=targets, actual_mw=demand.iloc[1:].to_numpy()), index=issues)
    np.testing.assert_equal(study.truth(frame, demand).to_numpy(), [1., 0., np.nan, np.nan, 1., 0.])
    assert np.isnan(study.truth(frame, demand.iloc[1:]).iloc[0])


def test_notifications_do_not_consult_evaluation_labels():
    issues = qmetrics._schedule().rename("issue_utc")
    frame = pd.DataFrame(dict(target_utc=issues+12*SLOT, label=0., fitted=True,
                              raw=.1, edge=.1, linear=.1, tree=.1), index=issues)
    annual = issues[issues.tz_convert(ZONE).year == 2026]
    frame.loc[[issues[2], annual[0], annual[3]], ["raw", "tree", "label"]] = [.2, .8, 1.]
    first, chosen, sweep = study.notify(frame)
    frame.loc[annual, "label"] = np.nan
    second, new, curves = study.notify(frame)
    pd.testing.assert_frame_equal(chosen, new)
    pd.testing.assert_frame_equal(sweep, curves)
    pd.testing.assert_frame_equal(first.filter(like="_alert"), second.filter(like="_alert"))
    assert not first.loc[annual[0], "baseline_alert"]  # no preceding scheduled risk
    assert first.loc[annual[3], "baseline_alert"] and first.loc[annual[0], "tree_alert"]
    assert chosen.budget.eq(0).all()
    assert chosen.set_index("model").loc["tree", "threshold"] == .8
    with pytest.raises(ValueError, match="unordered"):
        study.notify(frame.iloc[1:])


def test_verifier_checks_config_hashes_and_private_ledger(tmp_path):
    issues = pd.date_range("2025-06-01", periods=5, freq=SLOT, tz="UTC", name="issue_utc")
    ledger = pd.DataFrame(dict(target_utc=issues+12*SLOT, raw=.3), index=issues)
    tables = {"test": pd.DataFrame({"value": [.25]})}
    folder = tmp_path/"run"
    study.export(folder, tables, ledger, {}, ledger=True)
    study.verify(folder, tables, ledger, {}, ledger=True)
    with pytest.raises(FileExistsError):
        study.export(folder, tables, ledger, {})
    with pytest.raises(AssertionError):
        study.verify(folder, tables, ledger.assign(raw=.2), {}, ledger=True)
    with pytest.raises(ValueError, match="changed"):
        study.verify(folder, tables, ledger, {"foo": "new"})
    (folder/"test.csv").write_bytes(b"value\n0.25\n")
    with pytest.raises(ValueError, match="corrupt"):
        study.verify(folder, tables, ledger, {})

def read(name):
    return pd.read_csv(PATHS.reports/"v9"/(name+".csv"), dtype={"period": str})


def test_manifests_fold_boundaries_and_chosen_policies():
    root = PATHS.reports/"v9"
    meta = json.loads((root/"manifest.json").read_bytes())
    assert study.settings(study.inputs()).items() <= meta.items()
    assert set(meta["tables"]) == {f"{k}.csv" for k in (
        "alerts", "scores", "calibration", "sweep", "stability", "folds",
        "contrasts", "vs_raw", "timing", "decision")}
    for table, sha in meta["tables"].items():
        assert study._sha(root/table) == sha
    folds = read("folds")
    assert len(folds) == 22 and folds.scheduled.sum() == 32040
    assert (folds.scheduled == folds.fitted_n+folds.fallback_n).all()
    assert folds.features.eq(43).all()
    for key in ("last_target_end_utc", "last_history_end_utc"):
        assert (pd.to_datetime(folds[key], utc=True)+years.BUFFER <=
                pd.to_datetime(folds.cutoff_utc, utc=True)).all()
    dev = read("alerts").query("period == '2025'").set_index("model")
    grid = read("sweep")
    chosen = read("calibration")
    assert set(chosen.model) == set(metrics.MODELS[1:])
    for row in chosen.itertuples():
        assert row.budget == dev.loc["baseline", "fp"]
        assert pd.Timestamp(row.last_target_end_utc)+years.BUFFER <= (
            pd.Timestamp(row.first_eval_issue_utc)-years.MARGIN)
        search = grid.loc[grid.model == row.model]
        assert len(search) == 1001 and search.selected.sum() == 1
        assert search.eligible.equals(search.fp <= row.budget)
        best = search.loc[search.eligible].sort_values(
            ["tp", "fp", "threshold"], ascending=[False, True, False]).iloc[0]
        assert best.selected and best.threshold == row.threshold
        assert (row.tp, row.fp) == (best.tp, best.fp) == tuple(dev.loc[row.model, ["tp", "fp"]])
    assert len(read("stability")) == 44


def test_annual_alerts_timing_and_gate_are_reconcilable():
    alerts, timing = read("alerts"), read("timing")
    assert (alerts.tp+alerts.missed == alerts.starts).all()
    assert (alerts.tp+alerts.fp+alerts.unknown_alerts == alerts.alerts).all()
    assert (timing.unmatched == timing.ambiguous+timing.confirmed_unmatched).all()
    assert (timing.matched == timing.at_0+timing.early_30+timing.early_60).all()
    assert (timing.matched+timing.unmatched == timing.alerts).all()
    for (year, model), group in alerts.groupby(["year", "model"]):
        count = group.loc[group.period == str(year)].iloc[0]
        monthly = group.loc[group.period.str.contains("-")]
        assert len(monthly) == 11 and count.scheduled == 16020
        for key in ("scheduled", "n", "alerts", "tp", "fp", "starts", "loose_hits"):
            assert monthly[key].sum() == count[key]
        check = timing.loc[(timing.year == year) & (timing.model == model)].set_index("window_min")
        assert check.loc[0, "matched"] == count.tp
        assert check.loc[0, "confirmed_unmatched"] == count.fp
        assert check.loc[60, "matched"] == count.loose_hits
    gate = study.decision(dict(alerts=alerts, contrasts=read("contrasts")))
    pd.testing.assert_frame_equal(gate, read("decision"))
    assert not gate.passed.any()
