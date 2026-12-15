"""Offline volume mismatch marked at absolute final prices, not procurement P&L."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from src.config import PATHS
from src.ingestion.nodal_study import SNAPSHOT, MANIFEST
from src.models.demand_v2 import SLOT, ZONE
from src.models.forward import block_bounds
from src.models.nodal_study import load_panel
from src.v5 import benchmark, weather

NODE, SHARE = "OTA2201", .01
FACTOR = SHARE * SLOT / pd.Timedelta(hours=1)
MODELS = ("seasonal", "v4", "profile", "nhits", "dry", "weather")
ISSUE, TARGET = "issue_utc", "target_start_utc"
PRICES = PATHS.root / SNAPSHOT
LEDGER = PATHS.reports / "v6_exposure_predictions.csv.gz"
SCORES = PATHS.reports / "v6_exposure.csv"
META = PATHS.reports / "v6_exposure.json"


def forecasts():
    """Reconcile the already-scored six-hour comparisons before reading any prices."""
    frame = benchmark.primary(benchmark.PRIMARY.read_bytes())
    frame = frame[[ISSUE, TARGET, "actual_mw", "p50"]].rename(columns={"p50":"profile_mw"})
    peers = pd.read_csv(benchmark.PRIMARY, usecols=[ISSUE, "seasonal", "cat", "nhits"],
                        parse_dates=[ISSUE]).rename(columns={
                            "seasonal":"seasonal_mw", "cat":"v4_mw", "nhits":"nhits_mw"})
    frame = frame.merge(peers, on=ISSUE, how="left", validate="one_to_one")
    cases = pd.read_csv(weather.CASES, parse_dates=[
        ISSUE, TARGET, "cutoff_utc", "fit_utc", "init_utc"])
    weather.validate(cases)
    for key, model in [("no_weather", "dry"), ("weather", "weather"), ("v4", "v4")]:
        arm = cases[cases.model == key].sort_values(ISSUE).reset_index(drop=True)
        if not arm[[ISSUE, TARGET, "actual_mw"]].equals(frame[[ISSUE, TARGET, "actual_mw"]]):
            raise ValueError("Weather and profile cases do not agree")
        if key == "v4":
            np.testing.assert_allclose(frame.v4_mw, arm.p50, atol=1e-6, rtol=0)
        else:
            frame[model+"_mw"] = arm.p50
    return frame


def _grid(times):
    if (not isinstance(times.dtype, pd.DatetimeTZDtype) or str(times.dt.tz) != "UTC"
            or times.isna().any() or times.duplicated().any() or not times.dt.floor(SLOT).equals(times)):
        raise ValueError("Require unique UTC half-hour starts")


def settle(frame, panel):
    """Inner-match exact UTC target starts, never PRSS issue times or availability."""
    _grid(frame[ISSUE])
    _grid(frame[TARGET])
    if not (frame[ISSUE]+12*SLOT == frame[TARGET]).all():
        raise ValueError("Expected six-hour lead")
    fields = ["actual_mw", *[m+"_mw" for m in MODELS]]
    mw = frame[fields].to_numpy(dtype=float)
    if not np.isfinite(mw).all() or (mw < 0).any():
        raise ValueError("Invalid MW")
    price = panel.loc[panel.node == NODE, ["target", "final"]].rename(
        columns={"target":TARGET, "final":"price_nzd_mwh"})
    _grid(price[TARGET])
    data = frame[[ISSUE, TARGET, *fields]].merge(
        price.dropna(subset=["price_nzd_mwh"]), on=TARGET, how="inner", validate="one_to_one")
    data = data.sort_values(TARGET).reset_index(drop=True)
    if data.empty or not np.isfinite(data.price_nzd_mwh).all():
        raise ValueError("Missing or invalid matched settlements")
    price_abs = data.price_nzd_mwh.abs()
    data["top_1pct"] = price_abs.rank(ascending=False, method="first") <= np.ceil(len(data)*.01)
    for model in MODELS:
        data[model+"_nzd"] = FACTOR * (data[model+"_mw"] - data.actual_mw).abs() * price_abs
    return data


def _winter(frame):
    return frame[TARGET].dt.tz_convert(ZONE).dt.month.isin([6, 7, 8])


def summary(data, schedule):
    rows = []
    for period, sample, scheduled in (
        ("Jan–Nov 2026", data, len(schedule)),
        ("Winter 2026", data[_winter(data)], int(_winter(schedule).sum())),
    ):
        n = len(sample)
        if not n:
            raise ValueError(f"No observations in {period}")
        actual = sample.actual_mw.sum() * FACTOR
        for model in MODELS:
            signed = sample[model+"_mw"] - sample.actual_mw
            proxy = sample[model+"_nzd"]
            diff = proxy - sample.dry_nzd
            # Total-equivalent range: bootstrap paired means, multiply by fixed n.
            lo, hi = block_bounds(sample[TARGET], diff) * n
            rows.append(dict(
                period=period, model=model, scheduled=scheduled, matched=n,
                mae_mw=signed.abs().mean(), bias_mw=signed.mean(),
                abs_mwh=signed.abs().sum()*FACTOR, net_mwh=signed.sum()*FACTOR,
                actual_mwh=actual, exposure_nzd=proxy.sum(),
                nzd_per_mwh=proxy.sum()/actual if actual else None,
                top_1pct_share=proxy[sample.top_1pct].sum()/proxy.sum() if proxy.sum() else None,
                delta_vs_dry_nzd=diff.sum(), lo_nzd=lo, hi_nzd=hi))
    return pd.DataFrame(rows)


def run():
    frame = forecasts()
    data = settle(frame, load_panel(PRICES, PATHS.root / MANIFEST))
    scores = summary(data, frame)
    opts = dict(index=False, lineterminator="\n", float_format="%.10f")
    data.to_csv(LEDGER, **opts, compression={"method":"gzip", "mtime":0})
    scores.to_csv(SCORES, **opts)
    meta = dict(node=NODE, share=SHARE, period_minutes=30, horizon_hours=6, tail_slots=5,
                mode="retrospective_absolute_mismatch", primary="weather minus dry",
                top_price_periods=int(data.top_1pct.sum()), block_days=7, resamples=2000,
                seed=20261214, sha256={f.name:sha256(f.read_bytes()).hexdigest()
                                      for f in (PRICES, benchmark.PRIMARY, weather.CASES, LEDGER)})
    META.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
