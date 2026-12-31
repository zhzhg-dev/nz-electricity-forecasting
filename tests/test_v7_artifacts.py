"""Cheap consistency checks on published aggregates, without retraining."""
import json

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.registry import digest
from src.v7.study import _inputs

ROOT = PATHS.reports / "v7"


def test_public_inputs_and_results_match_manifest():
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    assert manifest["release"] == "hold"
    assert manifest["inputs"] == _inputs()
    assert set(manifest["tables"]) == {f"{key}.csv" for key in
        ("years", "points", "monthly", "weights", "folds", "quantile_folds", "intervals", "warnings")}
    for name, sha in manifest["tables"].items():
        assert digest((ROOT/name).read_bytes().replace(b"\r\n", b"\n")) == sha


def test_public_fits_never_use_unsettled_targets():
    def dates(values):
        return pd.to_datetime(values, utc=True)

    for name, cutoff, count, groups in [
        ("folds", "fit_utc", "evaluated", ["delay_slots", "model"]),
        ("quantile_folds", "cutoff_utc", "scored_n", ["model"]),
    ]:
        folds = pd.read_csv(ROOT/f"{name}.csv")
        assert (dates(folds[cutoff])-dates(folds.last_target_end_utc) >= pd.Timedelta(days=7)).all()
        assert (folds.groupby(groups)[count].sum() == 16020).all()
        assert (folds.groupby(groups)[cutoff].nunique() == 11).all()
    years = pd.read_csv(ROOT/"years.csv")
    assert (dates(years.fit_cutoff_utc)-dates(years.last_train_target_end_utc)
            >= pd.Timedelta(days=7)).all()
    assert set(years.year) == {2024, 2025, 2026}
    assert (years.n <= years.scheduled).all()


def test_monthly_mae_matches_full_panels_and_contrasts():
    months = pd.read_csv(ROOT/"monthly.csv")
    points = pd.read_csv(ROOT/"points.csv")
    totals = {}
    for key, frame in months.groupby(["delay_slots", "model"]):
        assert frame.target_month.tolist() == list(range(1, 12))
        assert frame.n.sum() == (16008 if key[0] == 5 else 16020)
        totals[key] = np.average(frame.mae_mw, weights=frame.n)
    for row in points[points.period == "all"].itertuples():
        observed = totals[row.delay_slots, row.model]
        ref = totals[row.delay_slots, row.reference]
        np.testing.assert_allclose([observed, ref, observed-ref],
                                   [row.mae_mw, row.reference_mae_mw, row.delta_mw], atol=2e-8)


def test_coverage_misses_and_peak_costs_reconcile():
    bands = pd.read_csv(ROOT/"intervals.csv")
    assert (bands.loc[bands.period == "all", "n"] == 11700).all()
    assert (bands.high_coverage.isna() == (bands.high_n == 0)).all()
    np.testing.assert_allclose(bands.coverage, 1-(bands.upper_misses+bands.lower_misses)/bands.n)
    by_method = bands.pivot(index=["period", "model"], columns="calibration", values="width_mw")
    assert (by_method.guard >= by_method[["pool90", "level28"]].max(axis=1)).all()
    alerts = pd.read_csv(ROOT/"warnings.csv")
    assert (alerts.caught <= alerts.starts).all()
    assert (alerts.loss_4to1 == 4*alerts.missed+alerts.false).all()
