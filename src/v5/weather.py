"""As-of weather and calibrated peak risk for delayed 6-hour UNI forecasts.

Replay only. Forecasts are vintage-aligned, but weather receipt and demand
latencies are scenarios. No code in this module controls the serving policy.
"""
from __future__ import annotations

import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.annual_weather import ARCHIVE, SNAPSHOTS, load_archive
from src.models.demand_v2 import SLOT, ZONE, boundary
from src.models.forward import SOURCES, block_bounds, history
from src.models.registry import HISTORY, digest
from src.v4.features import design
from src.v4.model import ALPHAS, FIELDS, THRESHOLD

LEAD = 12
DELAY = 5
MARGIN = pd.Timedelta(minutes=5)
BUFFER = pd.Timedelta(days=7)
START = boundary("2025-06-01")
THERMAL = boundary("2025-10-10")
FIRST_FIT = boundary("2025-11-01")
WINDOW = pd.Timedelta(days=365)
NEIGHBORS = 384
ALARM = .2
SEED = 5105
LAGS = {"no_weather": None, "weather": 8, "weather_slow": 12}
OUT = PATHS.reports
V4 = OUT / "v4_predictions.csv.gz"
CASES = OUT / "v5_weather_predictions.csv.gz"
SCORES = OUT / "v5_weather.csv"
FOLDS = OUT / "v5_weather_folds.csv"
RECORD = OUT / "v5_weather_run.json"
PARAMS = dict(loss_function="RMSE", depth=7, iterations=550, learning_rate=.065,
              random_seed=SEED, l2_leaf_reg=4, thread_count=3,
              verbose=False, allow_writing_files=False)


def weather_inputs(archive, issues, lag):
    """Lookup only complete 00 UTC runs, never fill holes with another vintage."""
    if lag not in (8, 12) or issues.tz is None:
        raise ValueError("Expected timezone-aware issues and an 8 or 12 h availability lag")
    issues = issues.tz_convert("UTC")
    init = (issues - MARGIN - pd.Timedelta(hours=lag)).floor("D")
    valid = (issues + LEAD * SLOT).floor("h")
    temperatures = archive.pivot(index=["init_utc", "valid_utc"], columns="site",
                                 values="temperature_c")[["Auckland", "Whangarei"]]

    def pair(hours=0, days=0):
        shift = pd.Timedelta(days=days)
        key = pd.MultiIndex.from_arrays([init - shift, valid - shift - pd.Timedelta(hours=hours)])
        vals = temperatures.reindex(key).to_numpy()
        if not np.isfinite(vals).all():
            raise ValueError("Missing weather: no substitution with future or observed data")
        return vals

    def heat(temp):
        return np.maximum(18 - temp, 0.)

    target, previous = pair(), pair(hours=9)
    # Last visible demand starts nine hours before the forecast target.
    change = heat(target) - heat(previous)
    recent = np.stack([heat(pair(hours=h)) for h in range(6)]).mean(axis=2).sum(axis=0)
    x = pd.DataFrame({
        "auckland_c": target[:, 0], "whangarei_c": target[:, 1],
        "site_spread": target[:, 0] - target[:, 1],
        "heating_degree_hours": recent,
        "cold_tail": np.maximum(12 - target, 0.).mean(axis=1)**2,
        "heating_change": change.mean(axis=1),
        "cooling": np.maximum(target-22, 0.).mean(axis=1),
    })
    for days in (1, 7):
        analog = heat(pair(days=days))
        gap = heat(target) - analog
        ramp = change - (analog - heat(pair(hours=9, days=days)))
        x[f"heat_diff_{days}d"] = gap.mean(axis=1)
        x[f"ramp_diff_{days}d"] = ramp.mean(axis=1)
    return init, x


def core_fit(demand):
    """Isolate one specialist point fit; no weather or 2026 labels in this estimator."""
    from catboost import CatBoostRegressor

    i = np.arange(HISTORY, demand.index.searchsorted(START - MARGIN - BUFFER, side="right")-1-LEAD)
    y = demand.to_numpy()[i+LEAD]
    # An internal hole can predate the artificial tail. Follow the V4 input contract.
    missing = np.r_[0, demand.isna().cumsum()]
    ok = ((missing[i-DELAY] - missing[i-HISTORY] <= 12-DELAY)
          & (missing[i-DELAY] - missing[i-8] < 8-DELAY) & np.isfinite(y))
    ok &= np.isfinite(demand.to_numpy()[(i+LEAD)[:, None] - 336*np.arange(1, 5)]).any(1)
    x = design(demand, i[ok], LEAD, DELAY)
    model = CatBoostRegressor(**PARAMS).fit(x, y[ok]-x.ramp.to_numpy())
    latest = demand.index[i[ok][-1] + LEAD] + SLOT
    if latest + BUFFER > START - MARGIN:
        raise ValueError("Late base label")
    return model, dict(base_train_n=len(x), base_last_target_end=latest.isoformat())


def inputs(demand, base):
    """Compute masked demand, target-independent regressors, and separate evaluation labels."""
    i = np.arange(demand.index.searchsorted(START), len(demand)-LEAD)
    issues = demand.index[i]
    x = design(demand, i, LEAD, DELAY)
    pred = base.predict(x, thread_count=3) + x.ramp.to_numpy()
    context = pd.DataFrame({
        "pred_mw": pred,
        "weekly_gap": pred-x.seasonal,
        "ramp_gap": pred-x.ramp,
        "holiday": x.holiday,
        "weekend": x.weekday >= 5,
        "sin": x.sin,
        "cos": x.cos,
        "prev_day_gap": pred-x.ramp-x.analog_96,
        "profile_sd": x.profile_sd,
    }).fillna(0.)
    return issues, context, demand.to_numpy()[i+LEAD]


def conditional(past, observed, forecast, n=NEIGHBORS):
    """Central forecasts define neighborhoods. No conditioning on the target outcome."""
    past, observed, forecast = map(np.asarray, (past, observed, forecast))
    if (not 1 <= n <= len(past) or len(observed) != len(past)
            or not all(np.isfinite(a).all() for a in (past, observed, forecast))):
        raise ValueError("Invalid calibration panel")
    order = np.argsort(past, kind="stable")
    sorted_load = past[order]
    residual = (observed-past)[order]
    # When the query crosses the midpoint between i and i+n, i+n displaces i.
    edges = (sorted_load[n:] + sorted_load[:-n]) / 2
    start = edges.searchsorted(forecast, side="left")
    draws = forecast[:, None] + residual[start[:, None] + np.arange(n)]
    quantiles = np.maximum(0, np.quantile(draws, ALPHAS, axis=1).T)
    risk = ((draws >= THRESHOLD).sum(axis=1) + .5) / (n + 1)
    return quantiles, risk


def walk_forward(issues, context, truth, archive, name):
    """Expanding monthly residual fit, rolling forecast-conditioned error distribution."""
    lag = LAGS[name]
    base = context.pred_mw.to_numpy()
    estimates = base.copy()
    x = context.copy()
    start = issues.searchsorted(THERMAL)
    vintage = pd.DataFrame(index=issues, columns=["auckland_c", "whangarei_c"], dtype=float)
    vintage["init_utc"] = pd.Series(pd.NaT, index=issues, dtype="datetime64[ns, UTC]")
    if lag:
        init, weather = weather_inputs(archive, issues[start:], lag)
        weather.index = x.index[start:]
        x = x.join(weather)
        vintage.iloc[start:, :2] = weather[["auckland_c", "whangarei_c"]].to_numpy()
        vintage.loc[issues[start:], "init_utc"] = init

    target_end = issues + (LEAD+1)*SLOT
    available = target_end + BUFFER
    months = pd.date_range(FIRST_FIT.tz_convert(ZONE), issues[-1].tz_convert(ZONE)
                           + pd.offsets.MonthBegin(), freq="MS").tz_convert("UTC")
    forecasts, folds = [], []
    for first, stop in zip(months[:-1], months[1:], strict=True):
        cutoff = first - MARGIN
        mature = (available <= cutoff) & np.isfinite(truth)
        train = mature & (issues >= THERMAL)
        pool = mature & (target_end > cutoff-BUFFER-WINDOW)
        test = (issues >= first) & (issues < stop)
        if not train.any() or not test.any() or (mature & test).any():
            raise ValueError("Invalid chronology")
        model = make_pipeline(StandardScaler(), Ridge(alpha=1200.))
        model.fit(x[train], (truth-base)[train])
        correction = model.predict(x[test]).clip(-150., 150.)
        estimates[test] = base[test]+correction
        # October and earlier forecasts are from the frozen point model;
        # thereafter use the already emitted predictions, never a refitted residual.
        q, risk = conditional(estimates[pool], truth[pool], estimates[test])
        f = vintage.loc[issues[test]].copy()
        f[list(FIELDS)] = q
        f["risk"] = risk
        f["model"] = name
        f["actual_mw"] = truth[test]
        f["fit_utc"] = cutoff
        f["target_start_utc"] = issues[test] + LEAD*SLOT
        f["base_mw"] = base[test]
        f["correction_mw"] = correction
        forecasts.append(f)
        folds.append(dict(model=name, fit_utc=cutoff, first_issue_utc=first,
                          last_label_end_utc=target_end[mature].max(), train_n=train.sum(),
                          calibration_n=pool.sum(), scored_grid_n=test.sum(),
                          clipped_n=(np.abs(correction) >= 150.).sum()))
    return pd.concat(forecasts).rename_axis("issue_utc"), pd.DataFrame(folds)


def reference(demand):
    manifest = json.loads((OUT/"v4_study.json").read_text(encoding="utf-8"))
    if digest(V4.read_bytes()) != manifest["cases_sha256"]:
        raise ValueError("V4 comparison input checksum mismatch")
    cols = ["issue_utc", "target_start_utc", "actual_mw", "delay_slots", "horizon_hours",
            *FIELDS, "risk"]
    frame = pd.read_csv(V4, usecols=cols, parse_dates=cols[:2])
    frame = frame[(frame.horizon_hours == LEAD/2) & (frame.delay_slots == DELAY)]
    frame = frame.set_index("issue_utc", verify_integrity=True).sort_index()
    if (len(frame) != 16008 or not (frame.index+LEAD*SLOT == frame.target_start_utc).all()):
        raise ValueError("Unexpected V4 issue or target")
    np.testing.assert_allclose(frame.actual_mw, demand.loc[frame.target_start_utc], atol=1e-6, rtol=0)
    return frame.drop(columns=["delay_slots", "horizon_hours"]).assign(model="v4")


def replay():
    demand = history(SNAPSHOTS)
    archive = load_archive()
    baseline = reference(demand)
    core, meta = core_fit(demand)
    grid = inputs(demand, core)
    parts, folds = [baseline], []
    for variant in LAGS:
        predictions, audit = walk_forward(*grid, archive, variant)
        parts.append(predictions.loc[baseline.index])
        folds.append(audit)
    cases = pd.concat(parts).reset_index()
    cases["cutoff_utc"] = cases.issue_utc - MARGIN
    return cases, pd.concat(folds, ignore_index=True), meta


def validate(cases):
    if set(cases.model) != {"v4", *LAGS}:
        raise ValueError("Incomplete model panel")
    v4 = cases[cases.model == "v4"].set_index("issue_utc", verify_integrity=True).sort_index()
    if len(v4) != 16008 or not (v4.index + LEAD*SLOT == v4.target_start_utc).all():
        raise ValueError("Unexpected issue grid")
    if not (cases.issue_utc-MARGIN == cases.cutoff_utc).all():
        raise ValueError("Unexpected issuance cutoff")
    q = cases[list(FIELDS)].to_numpy()
    if (not np.isfinite(q).all() or (np.diff(q, axis=1) < 0).any() or (q < 0).any()
            or not np.isfinite(cases.actual_mw).all() or not cases.risk.between(0, 1).all()):
        raise ValueError("Invalid distribution")
    for name, frame in cases.groupby("model"):
        frame = frame.set_index("issue_utc", verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(frame[["target_start_utc", "actual_mw"]],
                                      v4[["target_start_utc", "actual_mw"]])
        if name != "v4" and not (frame.fit_utc <= frame.cutoff_utc).all():
            raise ValueError("Fit after decision")
        lag = LAGS.get(name)
        if lag:
            eligible = (frame.cutoff_utc-pd.Timedelta(hours=lag)).dt.floor("D")
            if not (frame.init_utc == eligible).all():
                raise ValueError("Wrong weather vintage")
            if not np.isfinite(frame[["auckland_c", "whangarei_c"]]).all().all():
                raise ValueError("Incomplete weather")
        elif frame[["init_utc", "auckland_c", "whangarei_c"]].notna().any().any():
            raise ValueError("Weather inputs on a demand-only arm")


def score(cases):
    validate(cases)
    rows = []
    winter = cases.target_start_utc.dt.tz_convert(ZONE).dt.month.isin([6, 7, 8])
    for period, data in [("Jan–Nov 2026", cases), ("Winter 2026", cases[winter])]:
        arms = {k: v.sort_values("issue_utc") for k, v in data.groupby("model")}
        y = arms["v4"].actual_mw.to_numpy()
        high = y >= THRESHOLD
        for name in ("v4", *LAGS):
            frame = arms[name]
            q = frame[list(FIELDS)].to_numpy()
            diff = y[:, None]-q
            wis = 2*np.maximum(ALPHAS*diff, (ALPHAS-1)*diff).mean(axis=1)
            risk = frame.risk.to_numpy()
            alerts = risk >= ALARM
            err = q[:, 3]-y
            covered = (q[:, 0] <= y) & (q[:, -1] >= y)
            row = dict(period=period, model=name, n=len(y), high_n=high.sum(),
                       mae_mw=np.abs(err).mean(), high_mae_mw=np.abs(err[high]).mean(),
                       high_bias_mw=err[high].mean(), coverage_90=covered.mean(),
                       high_coverage_90=covered[high].mean(), width_mw=(q[:, -1]-q[:, 0]).mean(),
                       wis_mw=wis.mean(), brier=np.mean((risk-high)**2),
                       ap=average_precision_score(high, risk), alerts=alerts.sum(),
                       fp=(alerts & ~high).sum(), fn=(~alerts & high).sum())
            for ref, tag in (("v4", "v4"), ("no_weather", "dry")):
                delta = np.abs(err) - np.abs(arms[ref].p50.to_numpy()-y)
                row[f"delta_vs_{tag}_mw"] = delta.mean()
                row[f"{tag}_lo"], row[f"{tag}_hi"] = block_bounds(frame.target_start_utc, delta)
            rows.append(row)
    return pd.DataFrame(rows)


def run():
    with threadpool_limits(1):
        cases, folds, meta = replay()
        scores = score(cases)
    options = dict(index=False, float_format="%.10f", lineterminator="\n")
    cases.to_csv(CASES, **options, compression={"method": "gzip", "mtime": 0})
    scores.to_csv(SCORES, **options)
    folds.to_csv(FOLDS, **options)
    files = [V4, ARCHIVE, *[SNAPSHOTS / f"{name}.csv.gz" for name in SOURCES], CASES]
    meta.update(params=PARAMS, threshold_mw=THRESHOLD, alert_cutoff=ALARM,
                neighbors=NEIGHBORS, horizon_hours=LEAD/2, delay_slots=DELAY,
                calibration_days=WINDOW.days, label_buffer_days=BUFFER.days,
                issue_margin_minutes=MARGIN.total_seconds()/60, assumed_lag_hours=LAGS,
                runtime={p:version(p) for p in ("numpy", "pandas", "scikit-learn", "catboost")},
                sha256={path.name:digest(path.read_bytes()) for path in files})
    RECORD.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
