"""Reconcile a complete NZ winter and screen rolling cohorts for distribution changes."""
import argparse
import json
from contextlib import closing

import numpy as np
import pandas as pd

from src.config import PATHS
from src.ingestion.vintages import as_of, connect, utc
from src.models.demand_v2 import HORIZON_STEPS, SLOT, ZONE, boundary
from src.models.forward import summarize
from src.operations import forecasts, score_winter


def winter(frame):
    grid = pd.date_range(boundary("2026-06-01"), boundary("2026-09-01"), freq=SLOT, inclusive="left")
    rows = []
    for steps in HORIZON_STEPS:
        part = frame.loc[frame.target_start_utc.isin(grid) & (frame.horizon_hours == steps / 2)]
        if (not pd.DatetimeIndex(part.target_start_utc).equals(grid) or part.isna().any().any()
                or not (part.issue_utc + SLOT * steps == part.target_start_utc).all()
                or not (part.target_start_utc + SLOT == part.target_end_utc).all()):
            raise ValueError("Winter grid incomplete or shifted")
        heavy = part[part.actual_mw >= 1836]
        peak = part.loc[part.actual_mw.idxmax()]
        rows.append(dict(horizon_hours=steps / 2, **summarize(part, 1836, uncertainty=True),
                         high_mae=(heavy.blend_mw - heavy.actual_mw).abs().mean(),
                         high_bias=(heavy.blend_mw - heavy.actual_mw).mean(),
                         peak_target_utc=peak.target_start_utc, peak_mw=peak.actual_mw,
                         peak_forecast_mw=peak.blend_mw))
    return pd.DataFrame(rows)


def reference(frame):
    first = frame[frame.target_start_utc < boundary("2026-04-01")]
    bins = np.unique(first.actual_mw.quantile(np.arange(1, 10) / 10).values)
    ref = {"bins": bins.tolist(), "counts": counts(first.actual_mw, bins).tolist()}
    ref["mae"] = float((first.actual_mw - first.blend_mw).abs().mean())
    return ref


def counts(values, bins):
    return np.histogram(values, [-np.inf, *bins, np.inf])[0]


def screen(frame, ref):
    if len(frame) < 336:
        return {"n": len(frame), "status": "insufficient"}
    base = np.array(ref["counts"], dtype=float) + .5
    recent = counts(frame.actual_mw, ref["bins"]) + .5
    base, recent = base / base.sum(), recent / recent.sum()
    psi = float(((recent - base) * np.log(recent / base)).sum())
    predicted = frame.served_mw if "served_mw" in frame else frame.blend_mw
    err = predicted - frame.actual_mw
    ratio = float(err.abs().mean() / ref["mae"])
    flags = []
    if psi >= .2:
        flags.append("load shift")
    if ratio >= 1.25:
        flags.append("MAE rise")
    return dict(n=len(frame), psi=psi, mae_mw=float(err.abs().mean()), bias_mw=float(err.mean()),
                mae_ratio=ratio, status=" + ".join(flags) or "within limits")


def run():
    frame = pd.read_csv(PATHS.processed / "forward_predictions.csv.gz",
                        parse_dates=["issue_utc", "target_start_utc", "target_end_utc"])
    winter(frame).to_csv(PATHS.reports / "winter_2026.csv", index=False, float_format="%.8f")
    refs, rows = {}, []
    for lead, cohort in frame.groupby("horizon_hours"):
        refs[str(lead)] = reference(cohort)
        month = cohort.target_start_utc.dt.tz_convert(ZONE).dt.strftime("%Y-%m")
        for m, part in cohort[month >= "2026-04"].groupby(month):
            rows.append(dict(month=m, horizon_hours=lead, **screen(part, refs[str(lead)])))
    (PATHS.reports / "monitor_reference.json").write_text(json.dumps(refs, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(PATHS.reports / "drift.csv", index=False, float_format="%.8f")


def live(db, when):
    now = utc(when)
    labels = as_of(db, now).dropna()
    obs_end = labels.index.max() + SLOT if not labels.empty else None
    result = dict(as_of_utc=now.isoformat(), latest_end_utc=obs_end.isoformat() if obs_end else None,
                  delay_minutes=(now - obs_end).total_seconds() / 60 if obs_end else None, groups=[])
    rows = forecasts(db, when)
    if rows.empty:
        return result
    published = rows.tail(4).drop(columns=["blend_mw", "tree_mw", "baseline_mw"])
    result["latest"] = json.loads(published.to_json(orient="records", date_format="iso"))
    refs = json.loads((PATHS.reports / "monitor_reference.json").read_text())
    recent = rows[rows.target_start_utc >= now - pd.Timedelta(days=28)].copy()
    recent["actual_mw"] = recent.target_start_utc.map(labels)
    for (key, h), part in recent.groupby(["version", "horizon_hours"]):
        mature = part.dropna(subset=["actual_mw"])
        result["groups"].append(dict(version=key, horizon_hours=h, issued=len(part),
                                     **screen(mature, refs[str(h)])))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["live", "shadow", "winter-2027", "replay"], default="replay")
    parser.add_argument("--as-of", help="Shadow cutoff with explicit timezone (defaults to now)")
    parser.add_argument("--days", type=int, help="Shadow issue window, 1–366 UTC days (default 30)")
    args = parser.parse_args()
    if args.mode != "shadow" and (args.as_of is not None or args.days is not None):
        parser.error("--as-of and --days require --mode shadow")
    if args.mode == "replay":
        run()
    else:
        with closing(connect()) as db:
            now = pd.Timestamp.now(tz="UTC")
            if args.mode == "live":
                print(json.dumps(live(db, now), indent=2))
            elif args.mode == "shadow":
                from src.shadow import shadow_report
                cutoff = utc(args.as_of) if args.as_of is not None else now
                if cutoff > now:
                    parser.error("--as-of cannot be in the future")
                report = shadow_report(db, cutoff, 30 if args.days is None else args.days)
                print(json.dumps(report, indent=2, allow_nan=False))
            else:
                print(score_winter(db, now).to_csv(index=False))
