"""Reproduce the offline V8 D-family, not the weather arms or future holdout."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.forward import SOURCES, history
from src.models.registry import digest
from src.v5.weather import SNAPSHOTS
from src.v7 import years
from src.v8 import experiment, paired, results, solar

ORDER = experiment.ARMS
V7 = PATHS.reports/"v7"
SIZES = {2024: (16068, 14422), 2025: (16020, 14565), 2026: (16020, 16020)}
# Identity of the pre-existing local proposal, not a registration or runtime dependency.
DESIGN = "1e29e14b6198ef50c080b9508a8d2ccc30ef59634d1275eecdede6cd1c9c194c"


def inputs():
    expected = json.loads((V7/"manifest.json").read_bytes())
    observed = {}
    for name in SOURCES:
        path = SNAPSHOTS/f"{name}.csv.gz"
        observed[path.name] = digest(path.read_bytes())
        if observed[path.name] != expected["inputs"][path.name]:
            raise ValueError(f"unexpected snapshot {name}")
    observed["years.csv"] = digest((V7/"years.csv").read_bytes().replace(b"\r\n", b"\n"))
    if observed["years.csv"] != expected["tables"]["years.csv"]:
        raise ValueError("changed V7 baseline")
    return observed


def replay():
    demand = history(SNAPSHOTS)
    prior = pd.read_csv(V7/"years.csv")
    panes, fits = [], []
    for year in years.YEARS:
        table, audit = experiment.fold(demand, year)
        valid = table.route.eq("direct") & table.actual_mw.notna()
        if (len(table), valid.sum()) != SIZES[year]:
            raise ValueError("incorrect eligibility")
        control = prior[(prior.year == year) & (prior.period == "all")].iloc[0]
        if not (audit.train_n == control.train_n).all():
            raise ValueError("changed training cohort")
        err = (table.D00-table.actual_mw)[valid]
        np.testing.assert_allclose([err.abs().mean(), err.mean()],
                                   [control.mae_mw, control.bias_mw], atol=1e-4, rtol=0)
        panes.append(table)
        fits.append(audit)
    panel = pd.concat(panes)
    tables = results.evaluate(panel)
    tables["folds"] = pd.concat(fits, ignore_index=True)
    tables["decision"] = results.decision(tables, panel)
    return tables, panel.reset_index()


def export(folder, tables, panel, sources, *, ledger):
    folder.mkdir(exist_ok=False)
    hashes = {}
    for key, df in tables.items():
        path = folder/f"{key}.csv"
        df.to_csv(path, index=False, float_format="%.8f", lineterminator="\n")
        hashes[path.name] = digest(path.read_bytes())
    if ledger:
        panel.to_csv(folder/"predictions.csv.gz", index=False, float_format="%.8f",
                     lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    manifest = dict(study="V8 D", release="hold", evaluation="historical_replay",
                    design_sha256=DESIGN, base="c6aac7c", inputs=sources, tables=hashes,
                    params=years.PARAMS, solar=solar.VERSION, order=ORDER, order_seed=80127,
                    bootstrap_seed=paired.SEED, draws=paired.DRAWS, delay_slots=experiment.GAP,
                    horizon_slots=experiment.LEAD, label_delay_days=years.BUFFER.days,
                    versions={p: version(p) for p in ("catboost", "numpy", "pandas")})
    (folder/"manifest.json").write_bytes((json.dumps(manifest, indent=2)+"\n").encode())


def verify(folder, tables, panel, sources):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if (manifest["inputs"] != sources or manifest["design_sha256"] != DESIGN
            or set(manifest["tables"]) != {f"{k}.csv" for k in tables}):
        raise ValueError("unexpected inputs or reference tables")
    for name, table in tables.items():
        path = folder/f"{name}.csv"
        if digest(path.read_bytes().replace(b"\r\n", b"\n")) != manifest["tables"][path.name]:
            raise ValueError(f"changed reference table: {name}")
        actual = table.copy()
        for col in actual.select_dtypes(include="datetimetz"):
            actual[col] = actual[col].astype(str)
        pd.testing.assert_frame_equal(actual, pd.read_csv(path), check_dtype=False,
                                      rtol=0, atol=.0001, obj=name)
    ledger = folder/"predictions.csv.gz"
    if ledger.is_file():
        saved = pd.read_csv(ledger)
        for col in panel.select_dtypes(include="datetimetz"):
            saved[col] = pd.to_datetime(saved[col], utc=True)
        pd.testing.assert_frame_equal(panel, saved, check_dtype=False, rtol=0, atol=.0001)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--output", type=Path, help="write summaries in a new folder")
    dest.add_argument("--verify", type=Path, help="retrain and compare historical outputs")
    parser.add_argument("--ledger", action="store_true", help="export or require per-issue audit rows")
    args = parser.parse_args(argv)
    if args.ledger and not (args.output or args.verify):
        parser.error("--ledger needs --output or --verify")
    if args.ledger and args.verify and not (args.verify/"predictions.csv.gz").is_file():
        parser.error("missing prediction ledger")
    if args.output and args.output.exists():
        parser.error("refusing to overwrite existing results")
    sources = inputs()
    with threadpool_limits(1):
        tables, panel = replay()
    if args.output:
        export(args.output, tables, panel, sources, ledger=args.ledger)
    if args.verify:
        verify(args.verify, tables, panel, sources)
        rows = len(panel) if (args.verify/"predictions.csv.gz").is_file() else 0
        print(f"Verified {len(tables)} V8 tables and {rows} ledger rows.")
    print(tables["contrasts"].round(4).to_string(index=False))
    print(tables["decision"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
