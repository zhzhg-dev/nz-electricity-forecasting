"""Reconcile published results without training twelve trees in CI."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS
from src.models.registry import digest
from src.v8 import results, study

ROOT = PATHS.reports / "v8"


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"))


def test_frozen_design_sources_and_aggregates():
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    design = (PATHS.root/"docs/v8/experiments.json").read_bytes().replace(b"\r\n", b"\n")
    assert manifest["design_sha256"] == study.DESIGN == digest(design)
    spec = json.loads(design)
    assert [arm["id"] for arm in spec["arms"] if arm.get("family") == "D"] == manifest["order"]
    assert spec["inference"]["draws"] == manifest["draws"]
    assert spec["inference"]["seed"] == manifest["bootstrap_seed"]
    assert manifest["inputs"] == study.inputs()
    assert manifest["release"] == "hold"
    assert set(manifest["tables"]) == {s+".csv" for s in (
        "coverage", "folds", "scores", "contrasts", "strategy", "decision", "precision", "leave_out")}
    for name, sha in manifest["tables"].items():
        assert digest((ROOT/name).read_bytes().replace(b"\r\n", b"\n")) == sha


def test_schedule_eligibility_and_fallback_months():
    coverage = read("coverage")
    assert list(coverage.month) == [f"{y}-{m:02d}" for y in study.SIZES for m in range(1, 12)]
    assert (coverage.schedule == coverage.direct + coverage.fallback + coverage.unissued).all()
    assert (coverage.served_scored == coverage.schedule - coverage.missing_actual).all()
    assert coverage.unissued.sum() == 0
    assert coverage.direct.sum() == 45016
    assert coverage.fallback.sum() == 3092
    assert coverage.loc[coverage.month == "2024-11", "eligible"].item() == 0
    for table, denominator in [("scores", "eligible"), ("strategy", "served_scored")]:
        scores = read(table)
        for model, frame in scores.groupby("model"):
            monthly = frame.set_index("period").loc[coverage.month]
            np.testing.assert_array_equal(monthly.n, coverage[denominator])
            assert monthly.mae_mw.isna().equals(monthly.n.eq(0))
            total = frame.loc[frame.period == "all"].iloc[0]
            assert total.n == monthly.n.sum()
            assert total.mae_mw == pytest.approx((monthly.n*monthly.mae_mw).sum()/total.n,
                                                abs=2e-8), model


def test_folds_share_v7_targets_and_label_embargo():
    folds = read("folds")
    assert len(folds) == 12
    assert (pd.to_datetime(folds.cutoff_utc, utc=True)
            - pd.to_datetime(folds.last_target_end_utc, utc=True) >= pd.Timedelta(days=7)).all()
    prior = pd.read_csv(study.V7/"years.csv")
    scores = read("scores")
    for year, (scheduled, eligible) in study.SIZES.items():
        rows = folds[folds.year == year]
        v7 = prior[(prior.year == year) & (prior.period == "all")].iloc[0]
        assert tuple(rows.arm) == study.ORDER
        assert (rows.train_n == v7.train_n).all()
        assert (rows.scheduled == scheduled).all() and (rows.n == eligible).all()
        control = scores[(scores.period == str(year)) & (scores.model == "D00")].iloc[0]
        assert control.mae_mw == pytest.approx(v7.mae_mw, abs=.0001)


def test_primary_evidence_and_exclusions_are_paired():
    scores = read("scores")
    values = scores[scores.model == "D10"].set_index("period")
    delta = values.loc["all", "vs_D00_mw"]
    primary = read("contrasts").set_index("contrast").loc["D10-D00"]
    assert primary.delta_mw == pytest.approx(delta)
    assert primary.lo_7d < 0 < primary.hi_7d
    assert primary.lo_14d < 0 < primary.hi_14d
    omitted = read("leave_out")
    assert len(omitted) == 9 and omitted.excluded.is_unique
    for row in omitted.itertuples():
        drop = values.loc[row.excluded]
        assert drop.n + row.remaining == primary.n
        assert (row.delta_mw*row.remaining + drop.vs_D00_mw*drop.n)/primary.n == pytest.approx(
            delta, abs=2e-8)
    assert not read("decision").passed.all()


def test_gate_needs_two_years_and_both_strict_upper_bounds(tmp_path):
    with pytest.raises(SystemExit):
        study.main(["--verify", str(tmp_path), "--ledger"])
    tables = {"scores": read("scores"), "contrasts": read("contrasts")}
    pairs, scores = tables["contrasts"], tables["scores"]
    panel = pd.DataFrame(dict(route=["direct"], D10=[40.], D00=[41.]))
    selected = pairs.contrast == "D10-D00"
    pairs.loc[selected, ["delta_mw", "hi_7d", "hi_14d"]] = [-1., -.1, -.1]
    assert not results.decision(tables, panel).passed.all()
    scores.loc[(scores.period == "2024") & (scores.model == "D10"), "vs_D00_mw"] = -.1
    assert results.decision(tables, panel).passed.all()
    pairs.loc[selected, "hi_14d"] = 0.
    assert not results.decision(tables, panel).passed.all()
