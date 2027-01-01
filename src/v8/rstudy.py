"""Two-year UNI high-load replay; does not issue alerts or train serving artifacts."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.annual_weather import SNAPSHOTS
from src.models.demand_v2 import SLOT
from src.models.forward import history
from src.models.registry import digest
from src.v8 import paired, qarchive, qbase, qstudy, rclass, revents, rmetrics, rpoint, rreference, weather

ROOT = PATHS.reports/"v8q"


def inputs():
    sources = qstudy.inputs(qstudy.DEFAULT_EXTENSION)
    prior = json.loads((ROOT/"manifest.json").read_bytes())
    path = ROOT/"scores.csv"
    sha = digest(path.read_bytes().replace(b"\r\n", b"\n"))
    if prior["inputs"] != sources or sha != prior["tables"][path.name]:
        raise ValueError("changed V8 weather or demand controls")
    return dict(sources, v8q_scores=sha)


def assemble(panel, demand, points, risks, reference):
    # The annual scored windows are separate alert histories. Ground truth
    # before the first target, unlike a previous alert, remains observable.
    for data in (points, risks, reference):
        if not data.index.equals(panel.index):
            raise ValueError("mismatched issue grid")
    frame = panel.loc[panel.scored].copy().join(points).join(risks).join(reference)
    targets = pd.DatetimeIndex(frame.target_utc)
    np.testing.assert_allclose(demand.reindex(targets), frame.actual_mw, rtol=0, atol=1e-8)
    # Truth at target minus one slot is a scoring field only, after all forecasts.
    frame["previous_mw"] = demand.reindex(targets-SLOT).to_numpy()
    return frame


def evaluate(frame, point_folds, risk_folds):
    tables = rmetrics.evaluate(frame)
    tables["point_folds"] = point_folds
    tables["risk_folds"] = risk_folds
    return tables


def replay():
    demand = history(SNAPSHOTS)
    panel, contexts = qbase.build(demand)
    qstudy.check_base(panel)
    wx = weather.match(qarchive.load(qstudy.DEFAULT_EXTENSION), panel.index, 8)[1]
    reference = rreference.predict(panel, contexts["D10"], wx)
    points, pf = rpoint.predict(panel, contexts["D10"], wx, demand)
    risks, rf = rclass.predict(demand, panel, wx, points.dry_prob, progress=True)
    frame = assemble(panel, demand, points, risks, reference)
    return evaluate(frame, pf, rf), frame


def episodes(frame):
    """Private audit: one row per known start and policy, at the frozen threshold."""
    rows = []
    for model in rmetrics.MODELS:
        flags = revents.mark(frame, model, .2)
        starts = flags.loc[flags.start, ["caught", "exact", "loose", "lead_hours", "offset_minutes"]]
        data = frame.loc[starts.index, ["target_utc", "actual_mw", "previous_mw", model]]
        rows.append(data.rename(columns={model: "probability"}).join(starts).assign(model=model))
    return pd.concat(rows).sort_index(kind="stable")


def export(folder, tables, frame, sources, *, ledger):
    folder.mkdir(exist_ok=False)
    hashes = {}
    for name, table in tables.items():
        path = folder/f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10f", lineterminator="\n")
        hashes[path.name] = digest(path.read_bytes())
    if ledger:
        frame.to_csv(folder/"predictions.csv.gz", lineterminator="\n",
                     compression={"method": "gzip", "mtime": 0, "compresslevel": 3})
        episodes(frame).to_csv(folder/"episodes.csv", lineterminator="\n")
    meta = dict(study="V8 R", release="hold", evaluation="historical_replay", parent="07e12a8",
                inputs=sources, tables=hashes, threshold_mw=revents.HIGH_MW,
                alarm=.2, sensitivity=[.1, .5], false_negative_weight=4, horizon_slots=12,
                delay_slots=24, weather_lag_hours=8, margin_minutes=5, embargo_hours=168,
                classifier=rclass.PARAMS, seed=paired.SEED, draws=paired.DRAWS, spans=[7, 14],
                versions={k: version(k) for k in ("pandas", "numpy", "scikit-learn", "catboost")})
    (folder/"manifest.json").write_bytes((json.dumps(meta, indent=2)+"\n").encode())


def verify(folder, tables, frame, sources, *, ledger=False):
    meta = json.loads((folder/"manifest.json").read_bytes())
    if (meta["inputs"] != sources or meta["release"] != "hold"
            or meta["classifier"] != rclass.PARAMS or meta["alarm"] != .2
            or meta["threshold_mw"] != revents.HIGH_MW
            or set(meta["tables"]) != {f"{k}.csv" for k in tables}):
        raise ValueError("changed model, sources or references")
    for name, table in tables.items():
        path = folder/f"{name}.csv"
        if digest(path.read_bytes().replace(b"\r\n", b"\n")) != meta["tables"][path.name]:
            raise ValueError(f"corrupt reference: {name}")
        ref = pd.read_csv(path)
        for key in table.select_dtypes(include="datetimetz"):
            ref[key] = pd.to_datetime(ref[key], utc=True)
        pd.testing.assert_frame_equal(table, ref, check_dtype=False, rtol=0, atol=1e-6, obj=name)
    if ledger:
        for name, table in [("predictions.csv.gz", frame), ("episodes.csv", episodes(frame))]:
            # A float32 column (e.g. the V6 ramp) is written as the shortest
            # decimal that round-trips to that dtype, not as a float64 literal.
            ref = pd.read_csv(folder/name, index_col="issue_utc", parse_dates=["issue_utc"],
                              float_precision="round_trip")
            for key in table.select_dtypes(include=["float32"]):
                ref[key] = ref[key].astype(table[key].dtype)
                np.testing.assert_array_equal(table[key].to_numpy(), ref[key].to_numpy())
            for key in table.select_dtypes(include="datetimetz"):
                ref[key] = pd.to_datetime(ref[key], utc=True)
            pd.testing.assert_frame_equal(table, ref, check_dtype=False, check_freq=False,
                                          rtol=0, atol=1e-6, obj=name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--verify", type=Path, help="refit and compare with an existing report")
    dest.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--ledger", action="store_true", help="also save or verify prediction and event rows")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("refusing to replace existing results")
    if args.verify and args.ledger and not all(
            (args.verify/name).is_file() for name in ["predictions.csv.gz", "episodes.csv"]):
        parser.error("private ledgers missing")
    sources = inputs()
    with threadpool_limits(1):
        tables, frame = replay()
    if args.verify:
        verify(args.verify, tables, frame, sources, ledger=args.ledger)
        print(f"Verified {len(tables)} risk tables" + (" and both ledgers." if args.ledger else "."))
    else:
        export(args.output, tables, frame, sources, ledger=args.ledger)
    print(tables["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
