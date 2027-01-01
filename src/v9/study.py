"""Compare forecast-based peak onset notifications on a historical UNI replay."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.models.annual_weather import SNAPSHOTS
from src.models.demand_v2 import SLOT, ZONE
from src.models.forward import history
from src.models.registry import digest
from src.v7 import years
from src.v8 import paired, qarchive, qbase, qmetrics, qstudy, revents, rpoint, rstudy, weather
from src.v9 import metrics, model, policy, timing

PROTOCOL = Path(__file__).resolve().parents[2]/"docs"/"v9_onset.json"


def truth(panel, demand):
    """Target and predecessor are labels only, never available to the feature builder."""
    targets = pd.DatetimeIndex(panel.target_utc)
    actual = demand.reindex(targets).to_numpy(float)
    previous = demand.reindex(targets-SLOT).to_numpy(float)
    np.testing.assert_allclose(actual, panel.actual_mw, rtol=0, atol=1e-8)
    known = np.isfinite(actual) & np.isfinite(previous)
    onset = (actual >= revents.HIGH_MW) & (previous < revents.HIGH_MW)
    return pd.Series(np.where(known, onset, np.nan), index=panel.index, name="label")


def notify(frame):
    """Tune only on development-year issues. No feedback from the evaluation year."""
    if not frame.index.equals(qmetrics._schedule()):
        raise ValueError("missing or unordered onset issues")
    frame = frame.copy()
    if not frame.raw.between(0., 1.).all():
        raise ValueError("invalid baseline probability")
    previous = frame.raw.reindex(frame.index-SLOT).to_numpy()
    frame["baseline_alert"] = (previous < .2) & frame.raw.ge(.2)
    dev = frame.loc[frame.index.tz_convert(ZONE).year == 2025]
    if dev.target_utc.max()+SLOT+years.BUFFER > frame.index[len(dev)]-years.MARGIN:
        raise ValueError("calibration labels not yet mature")
    budget = int((dev.baseline_alert & dev.label.eq(0)).sum())
    chosen, curves = [], []
    for key in metrics.MODELS[1:]:
        cut, grid = policy.choose(dev.index, dev[key], dev.label, budget)
        grid["model"] = key
        grid["selected"] = grid.threshold == cut
        curves.append(grid)
        selected = grid.loc[grid.selected].iloc[0]
        chosen.append(dict(model=key, threshold=cut, budget=budget, tp=selected.tp, fp=selected.fp,
                           last_target_end_utc=dev.target_utc.max()+SLOT,
                           first_eval_issue_utc=frame.index[len(dev)]))
        frame[key+"_alert"] = policy.pulses(frame.index, frame[key], cut)
    return frame, pd.DataFrame(chosen), pd.concat(curves, ignore_index=True)

def stability(frame):
    """Post-hoc: how much does one 2025 month's truth influence the cutoff?

    Retain every issue for the cooldown and leave historical fits unchanged.
    None of these alternative cutoffs are applied to 2026.
    """
    dev = frame.loc[frame.index.tz_convert(ZONE).year == 2025]
    months = dev.target_utc.dt.tz_convert(ZONE).dt.month
    rows = []
    for month in range(1, 12):
        label = dev.label.mask(months == month)
        budget = int((dev.baseline_alert & label.eq(0)).sum())
        for key in metrics.MODELS[1:]:
            cut, grid = policy.choose(dev.index, dev[key], label, budget)
            selected = grid.loc[grid.threshold == cut].iloc[0]
            rows.append(dict(model=key, omit_month=month, starts=label.eq(1).sum(),
                             budget=budget, threshold=cut, tp=selected.tp, fp=selected.fp))
    return pd.DataFrame(rows)


def decision(tables):
    annual = tables["alerts"].loc[lambda f: f.period == "2026"].set_index("model")
    contrast = tables["contrasts"].loc[lambda f: f.period == "2026"].set_index("model")
    base, tree = annual.loc["baseline"], annual.loc["tree"]
    diff = contrast.loc["tree"]
    return pd.DataFrame([
        ("exact_hits", tree.tp, ">", base.tp, tree.tp > base.tp),
        ("false_notifications", tree.fp, "<=", base.fp, tree.fp <= base.fp),
        ("recall_lo_7d", diff.recall_lo_7d, ">", 0., diff.recall_lo_7d > 0.),
        ("recall_lo_14d", diff.recall_lo_14d, ">", 0., diff.recall_lo_14d > 0.),
    ], columns=["rule", "value", "operator", "threshold", "passed"])


def evaluate(panel, context, wx, points, demand):
    label = truth(panel, demand)
    scores, folds = model.fit(panel, context, wx, points, label, progress=True)
    frame = panel.loc[panel.scored, ["target_utc"]].join(label).join(scores)
    frame["raw"] = points.R0
    frame, thresholds, sweep = notify(frame)
    tables = metrics.evaluate(frame)
    prior = pd.read_csv(PATHS.reports/"v8r"/"warnings.csv")
    control = prior.loc[(prior.model == "R0") & (prior.threshold == .2)].set_index("period")
    for row in tables["alerts"].query("model == 'baseline'").itertuples():
        ref = control.loc[row.period]
        if (row.tp, row.starts, row.loose_hits) != (ref.exact, ref.starts, ref.loose):
            raise ValueError(f"V8 start count mismatch: {row.period}")
    tables.update(calibration=thresholds, sweep=sweep, folds=folds)
    tables.update(timing=timing.evaluate(frame), stability=stability(frame))
    tables["decision"] = decision(tables)
    return tables, frame


def replay():
    demand = history(SNAPSHOTS)
    panel, contexts = qbase.build(demand)
    qstudy.check_base(panel)
    wx = weather.match(qarchive.load(qstudy.DEFAULT_EXTENSION), panel.index, 8)[1]
    points, _ = rpoint.predict(panel, contexts["D10"], wx, demand)
    return evaluate(panel, contexts["D10"], wx, points, demand)


def _sha(path):
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def inputs():
    sources = rstudy.inputs()
    prior = PATHS.reports/"v8r"
    meta = json.loads((prior/"manifest.json").read_bytes())
    sha = _sha(prior/"warnings.csv")
    if (meta["inputs"] != sources or sha != meta["tables"]["warnings.csv"]
            or meta["threshold_mw"] != revents.HIGH_MW or meta["alarm"] != .2):
        raise ValueError("changed V8 source or warning controls")
    return dict(sources, v8r_warnings=sha, onset_protocol=_sha(PROTOCOL))


def settings(sources):
    return dict(study="V9 onset", release="hold", evaluation="historical_replay",
                inputs=sources, classifier=model.PARAMS, linear_c=model.LINEAR_C,
                minimums=[model.MIN_POSITIVE, model.MIN_DAYS, model.MIN_NEGATIVE],
                seed=paired.SEED, draws=paired.DRAWS, spans=[7, 14])


def export(folder, tables, frame, sources, *, ledger=False):
    folder.mkdir(exist_ok=False)
    hashes = {}
    for name, table in tables.items():
        path = folder/f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10f", lineterminator="\n")
        hashes[path.name] = _sha(path)
    if ledger:
        frame.to_csv(folder/"predictions.csv.gz", lineterminator="\n",
                     compression={"method": "gzip", "mtime": 0, "compresslevel": 3})
    meta = dict(**settings(sources), tables=hashes,
                versions={k: version(k) for k in ("pandas", "numpy", "scikit-learn", "catboost")})
    (folder/"manifest.json").write_bytes((json.dumps(meta, indent=2)+"\n").encode())


def _compare(path, table, *, indexed=False):
    options = dict(index_col="issue_utc", parse_dates=["issue_utc"]) if indexed else {}
    ref = pd.read_csv(path, float_precision="round_trip", dtype={"period": str}, **options)
    for key in table.select_dtypes(include="datetimetz"):
        ref[key] = pd.to_datetime(ref[key], utc=True)
    pd.testing.assert_frame_equal(table, ref, check_dtype=False, check_freq=False,
                                  rtol=0, atol=1e-7, obj=path.name)


def verify(folder, tables, frame, sources, *, ledger=False):
    meta = json.loads((folder/"manifest.json").read_bytes())
    if (any(meta.get(k) != value for k, value in settings(sources).items())
            or set(meta["tables"]) != {f"{k}.csv" for k in tables}):
        raise ValueError("changed inputs, parameters or tables")
    for name, table in tables.items():
        path = folder/f"{name}.csv"
        if _sha(path) != meta["tables"][path.name]:
            raise ValueError(f"corrupt reference: {name}")
        _compare(path, table)
    if ledger:
        _compare(folder/"predictions.csv.gz", frame, indexed=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="write to a new directory")
    action.add_argument("--verify", type=Path, help="refit and compare to an existing result")
    parser.add_argument("--ledger", action="store_true", help="also write or verify private predictions")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("refusing to replace existing results")
    if args.verify and args.ledger and not (args.verify/"predictions.csv.gz").is_file():
        parser.error("missing private ledger")
    sources = inputs()
    with threadpool_limits(1):
        tables, frame = replay()
    if args.verify:
        verify(args.verify, tables, frame, sources, ledger=args.ledger)
        print(f"Verified {len(tables)} tables" + (" and private predictions." if args.ledger else "."))
    else:
        export(args.output, tables, frame, sources, ledger=args.ledger)
    print(tables["decision"].to_string(index=False))


if __name__ == "__main__":
    main()
