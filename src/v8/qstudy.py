"""Offline V8 weather comparison. Train on annual out-of-time D residuals only."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.annual_weather import ARCHIVE, SNAPSHOTS
from src.models.demand_v2 import ZONE
from src.models.forward import history
from src.models.registry import digest
from src.v7 import quantiles, years
from src.v8 import paired, qarchive, qbase, qfit, qmetrics, study

DEFAULT_EXTENSION = SNAPSHOTS/"v8"
LEDGERS = {lag: f"predictions_{lag}h.csv.gz" for lag in (8, 12)}


def inputs(extension):
    sources = study.inputs()
    for p in [ARCHIVE, extension/qarchive.FILE, extension/qarchive.INDEX,
              extension/"ifs_manifest.json", PATHS.reports/"v8/scores.csv",
              PATHS.root/"docs/v8/experiments.json"]:
        raw = p.read_bytes()
        sources[p.name] = digest(raw if p.suffix == ".gz" else raw.replace(b"\r\n", b"\n"))
    if sources["experiments.json"] != study.DESIGN:
        raise ValueError("design changed")
    return sources


def check_base(panel):
    """Tie forecasts to the four frozen annual D controls on the original support."""
    scores = pd.read_csv(PATHS.reports/"v8/scores.csv").set_index(["period", "model"])
    grid = pd.date_range(pd.Timestamp("2024-01-01", tz=ZONE),
                         pd.Timestamp("2026-12-01", tz=ZONE)-pd.Timedelta(hours=6),
                         freq="30min", inclusive="left").tz_convert("UTC")
    if not grid.equals(panel.index) or not pd.DatetimeIndex(panel.target_utc).equals(
            grid + pd.Timedelta(hours=6)):
        raise ValueError("incomplete annual training calendar")
    nz = panel.target_utc.dt.tz_convert(ZONE)
    year = panel.index.tz_convert(ZONE).year
    if not panel.scored.equals((nz.dt.month < 12) & (year == nz.dt.year) & (year > 2024)):
        raise ValueError("unexpected scoring population")
    for y in years.YEARS:
        keep = (year == y) & (nz.dt.year == y) & (nz.dt.month < 12)
        rows = panel[keep & panel.route.eq("direct") & panel.actual_mw.notna()]
        if (keep.sum(), len(rows)) != study.SIZES[y]:
            raise ValueError("changed annual panel")
        for key in qbase.ARMS:
            error = rows[key] - rows.actual_mw
            ref = scores.loc[(str(y), key)]
            np.testing.assert_allclose([error.abs().mean(), error.mean()], [ref.mae_mw, ref.bias_mw],
                                       atol=.0001, rtol=0)


def baseline(panels):
    """Show whether residual correction beats doing nothing, not just its dry twin."""
    rows = []
    for lag, frame in panels.items():
        start = pd.DatetimeIndex(frame.target_utc)
        for label, mask in qmetrics._periods(start):
            if label not in {"all", "winter", "2025", "2026", "2025_winter", "2026_winter"}:
                continue
            data = frame.loc[mask & frame.fitted & frame.actual_mw.notna()]
            for arm in ("Q100", "Q101"):
                dry = (data.D10-data.actual_mw).abs()
                loss = (data[arm+"_p50"]-data.actual_mw).abs()
                delta = (loss-dry).to_numpy()
                bounds = paired.bounds(pd.DatetimeIndex(data.target_utc), delta) if len(data) else {}
                rows.append(dict(lag_hours=lag, period=label, contrast=arm+"-D10", n=len(data),
                                 mae_mw=loss.mean(), reference_mae_mw=dry.mean(),
                                 delta_mw=loss.mean()-dry.mean(), **bounds))
    return pd.DataFrame(rows)


def evaluate(panels, folds):
    from src.v8 import qintervals

    tables = qmetrics.evaluate(panels)
    tables["baseline"] = baseline(panels)
    tables["folds"] = folds
    tables.update(qintervals.evaluate(panels[8]))
    return tables


def replay(extension, progress=False):
    archive = qarchive.load(extension)
    panel, features = qbase.build(history(SNAPSHOTS))
    check_base(panel)
    panels, folds = {}, []
    for lag in LEDGERS:
        panels[lag], table = qfit.fit(panel, features, archive, lag, progress=progress)
        folds.append(table)
    return evaluate(panels, pd.concat(folds, ignore_index=True)), panels, panel


def export(folder, tables, panels, sources, *, ledger, base):
    folder.mkdir(exist_ok=False)
    hashes = {}
    for name, table in tables.items():
        path = folder/f"{name}.csv"
        table.to_csv(path, index=False, lineterminator="\n", float_format="%.8f")
        hashes[path.name] = digest(path.read_bytes())
    if ledger:
        base.to_csv(folder/"annual_base.csv.gz", lineterminator="\n",
                    compression={"method": "gzip", "mtime": 0, "compresslevel": 3})
        for lag, frame in panels.items():
            frame.to_csv(folder/LEDGERS[lag], lineterminator="\n",
                         compression={"method": "gzip", "mtime": 0, "compresslevel": 3})
    info = dict(study="V8 Q", release="hold", mode="historical_replay", parent="2f712de",
                inputs=sources, tables=hashes, design_sha256=study.DESIGN, horizon_slots=12,
                delay_slots=24, assumed_lag_hours=list(LEDGERS), embargo_hours=168,
                cutoff_margin_minutes=5, order=qfit.ARMS, stress_order=qfit.STRESS,
                params=quantiles.PARAMS, base_params=years.PARAMS, draws=paired.DRAWS, seed=paired.SEED,
                versions={p: version(p) for p in ("catboost", "numpy", "pandas")})
    (folder/"manifest.json").write_bytes((json.dumps(info, indent=2)+"\n").encode())


def verify(folder, tables, sources):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if (manifest["inputs"] != sources or manifest["release"] != "hold"
            or manifest["params"] != quantiles.PARAMS or manifest["base_params"] != years.PARAMS
            or manifest["order"] != list(qfit.ARMS) or manifest["stress_order"] != list(qfit.STRESS)
            or set(manifest["tables"]) != {f"{k}.csv" for k in tables}):
        raise ValueError("unexpected inputs, model or table set")
    for name, frame in tables.items():
        ref = folder/f"{name}.csv"
        if digest(ref.read_bytes().replace(b"\r\n", b"\n")) != manifest["tables"][ref.name]:
            raise ValueError(f"changed reference table: {name}")
        reference = pd.read_csv(ref)
        for c in frame.select_dtypes(include="datetimetz"):
            reference[c] = pd.to_datetime(reference[c], utc=True).dt.tz_convert(frame[c].dt.tz)
        pd.testing.assert_frame_equal(frame, reference, check_dtype=False, atol=.0001, rtol=0, obj=name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--verify", type=Path, help="refit all models and check aggregate results")
    dest.add_argument("--output", type=Path, help="export results to a new directory")
    parser.add_argument("--extension", type=Path, default=DEFAULT_EXTENSION)
    parser.add_argument("--ledger", action="store_true", help="also export private prediction ledgers")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("refusing to replace files")
    if args.ledger and not args.output:
        parser.error("--ledger requires --output")
    sources = inputs(args.extension)
    with threadpool_limits(1):
        tables, panels, base = replay(args.extension, progress=True)
    if args.output:
        export(args.output, tables, panels, sources, ledger=args.ledger, base=base)
    else:
        verify(args.verify, tables, sources)
        print(f"Verified {len(tables)} Q tables.")
    print(tables["decision"].to_string(index=False))
    print(tables["interval_decision"].to_string(index=False))


if __name__ == "__main__":
    main()
