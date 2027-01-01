"""Check public evidence and cohort integrity without refitting 232 models in CI."""
import json

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.registry import digest
from src.v8 import qfit, qstudy

REPORT = PATHS.reports/"v8q"


def read(name):
    return pd.read_csv(REPORT/f"{name}.csv")


def test_report_is_complete_and_pinned():
    manifest = json.loads((REPORT/"manifest.json").read_bytes())
    assert manifest["inputs"] == qstudy.inputs(qstudy.DEFAULT_EXTENSION)
    assert manifest["release"] == "hold"
    assert set(manifest["tables"]) == {f"{k}.csv" for k in (
        "coverage", "folds", "scores", "strategy", "decision", "contrasts", "baseline",
        "interval_scores", "interval_decision", "interval_contrasts")}
    for name, expected in manifest["tables"].items():
        assert digest((REPORT/name).read_bytes().replace(b"\r\n", b"\n")) == expected


def test_each_month_shares_mature_labels_and_scored_rows():
    fits = read("folds")
    last = pd.to_datetime(fits.last_target_end_utc, utc=True)
    cutoff = pd.to_datetime(fits.cutoff_utc, utc=True)
    assert (last+pd.Timedelta(days=7) <= cutoff).all()
    assert (fits.train_n >= 1344).all() and (fits.train_days >= 28).all()
    assert len(fits) == 220 and not fits.cold_start.any()
    for (lag, _, _), rows in fits.groupby(["lag_hours", "year", "month"]):
        assert tuple(rows.arm) == (qfit.ARMS if lag == 8 else qfit.STRESS)
        for key in ["train_n", "train_days", "last_target_end_utc", "fitted_n", "scheduled"]:
            assert rows[key].nunique() == 1
        assert (rows.crossings <= rows.fitted_n).all()


def test_weather_and_strategy_denominators_match():
    coverage = read("coverage")
    assert (coverage.eligible == coverage.ready + coverage.missing_weather_eligible).all()
    assert (coverage.scheduled == coverage.served_scored + coverage.missing_actual
            + coverage.unissued_observed).all()
    assert (coverage.scheduled == coverage.fitted + coverage.weekly_fallback
            + coverage.unissued + coverage.missing_weather + coverage.cold_start).all()
    totals = coverage[coverage.period == "all"]
    assert totals.n.eq(30585).all() and totals.scheduled.eq(32040).all()
    assert totals.served_scored.eq(32026).all()
    for filename, count in [("scores", "n"), ("strategy", "served_scored")]:
        rows = read(filename)
        for (lag, _), block in rows.groupby(["lag_hours", "model"]):
            counts = coverage.loc[coverage.lag_hours == lag].set_index("period")[count]
            np.testing.assert_array_equal(block.n, counts.loc[block.period])
            months = block[block.period.str.contains("-")]
            assert len(months) == 22
            np.testing.assert_allclose(np.average(months.mae_mw, weights=months.n),
                                       block[block.period == "all"].mae_mw.item(), atol=2e-8, rtol=0)


def test_all_weather_contrasts_reconcile():
    scores = read("scores").set_index(["lag_hours", "period", "model"])
    for row in read("contrasts").itertuples():
        a, b = row.contrast.split("-")
        candidate = scores.loc[(row.lag_hours, row.period, a)]
        reference = scores.loc[(row.lag_hours, row.period, b)]
        assert row.n == reference.n == candidate.n
        np.testing.assert_allclose(candidate.mae_mw-reference.mae_mw, row.delta_mw, atol=2e-8, rtol=0)
        np.testing.assert_allclose(-row.delta_mw/reference.mae_mw, row.gain_fraction, atol=2e-8, rtol=0)
    assert read("decision").passed.all()


def test_h3_does_not_count_missing_intervals_as_hits():
    s = read("interval_scores")
    assert (s.n <= s.issued).all() and (s.issued <= s.scheduled).all()
    np.testing.assert_allclose(s.coverage, 1 - (s.upper_misses+s.lower_misses)/s.n, atol=1e-8)
    main = s[(s.period == "all") & (s.stratum == "all")].set_index("model")
    assert main.n.eq(23398).all() and main.scheduled.eq(23400).all()
    assert main.pinball_50.nunique() == 1
    assert main.loc["I2", "interval_score"] > main.loc["I1", "interval_score"]
    rules = read("interval_decision")
    assert not rules[rules.period == "all"].passed.all()
