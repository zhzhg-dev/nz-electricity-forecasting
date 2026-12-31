"""Offline V7 replay. Produces aggregate research tables only, never production artifacts."""
import argparse
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.models.demand_v2 import ZONE
from src.models.forward import SOURCES
from src.models.registry import digest
from src.v5 import benchmark, weather
from src.v6 import long_gap
from src.v7 import blend, intervals, long, metrics, years

SHORT = (("equal", "nhits"), ("equal", "weather"), ("equal", "dry_mix"),
         ("adaptive", "equal"), ("slow_mix", "nhits"))
LONG = (("frozen", "weekly"), ("weather", "frozen"), ("weather", "no_weather"),
        ("weather_slow", "no_weather"))
EXTRA = (("weather", "refit"), ("quantile", "quantile_dry"), ("quantile", "weather"),
         ("quantile", "empirical_p50"), ("quantile", "refit"), ("quantile", "frozen"),
         ("quantile_slow", "quantile_dry"), ("quantile_slow", "quantile"))


def _inputs():
    files = [benchmark.PRIMARY, weather.CASES, weather.ARCHIVE, long_gap.ARTIFACT,
             *(weather.SNAPSHOTS/f"{name}.csv.gz" for name in SOURCES)]
    return {p.name: digest(p.read_bytes()) for p in files}


def replay():
    demand = weather.history(weather.SNAPSHOTS)
    archive = weather.load_archive()
    refits = {}
    annual = years.run(demand, predictions=refits.__setitem__)
    short = blend.panel()
    weights = short.weight.groupby(short.index.tz_convert(ZONE).month).first()
    tables = {"years": annual, "weights": weights.rename_axis("issue_month").reset_index()}
    paired = [metrics.points(short, 5, SHORT)]
    monthly = [metrics.by_month(short, 5)]
    warnings, intervals_scored, chronology, q_fits = [], [], [], []
    for slots in long.DELAYS:
        data, arms, folds = long.panel(demand, archive, slots)
        chronology.append(folds)
        contrasts = LONG
        if slots == 24:
            if not data.index.equals(refits[2026].index):
                raise ValueError("annual refit and weather clocks differ")
            data["refit"] = refits[2026]
            contrasts = LONG + EXTRA
            for name in ("no_weather", "weather", "quantile_dry", "quantile", "quantile_slow"):
                intervals_scored.append(intervals.compare(name, arms[name], data.actual_mw))
                if name.startswith("quantile"):
                    q_fits.append(pd.DataFrame(arms[name].attrs["folds"]).assign(model=name))
        paired.append(metrics.points(data, slots, contrasts))
        monthly.append(metrics.by_month(data, slots))
        warnings.append(metrics.warnings(data, arms, demand, slots))
    for name, frames in (("points", paired), ("monthly", monthly), ("warnings", warnings),
                         ("intervals", intervals_scored), ("folds", chronology),
                         ("quantile_folds", q_fits)):
        tables[name] = pd.concat(frames, ignore_index=True)
    return tables



def export(tables, folder):
    folder.mkdir(exist_ok=False)
    hashes = {}
    for key, table in tables.items():
        path = folder / f"{key}.csv"
        table.to_csv(path, index=False, float_format="%.8f", lineterminator="\n")
        hashes[path.name] = digest(path.read_bytes())
    manifest = dict(mode="offline_research", release="hold", zone=ZONE,
                    horizon_slots=12, target_duration_minutes=30, label_buffer_days=7,
                    versions={p: version(p) for p in
                              ("pandas", "numpy", "scikit-learn", "catboost", "threadpoolctl")},
                    inputs=_inputs(), tables=hashes)
    (folder / "manifest.json").write_bytes((json.dumps(manifest, indent=2)+"\n").encode())


def verify(tables, folder):
    recorded = json.loads((folder / "manifest.json").read_bytes())
    if _inputs() != recorded["inputs"] or {f"{k}.csv" for k in tables} != set(recorded["tables"]):
        raise ValueError("changed inputs or table set")
    for key, table in tables.items():
        path = folder / f"{key}.csv"
        if digest(path.read_bytes().replace(b"\r\n", b"\n")) != recorded["tables"][path.name]:
            raise ValueError(f"changed reference table {key}")
        # Compare CSV representations so timestamps and missing cells are portable.
        actual = pd.read_csv(StringIO(table.to_csv(index=False)))
        pd.testing.assert_frame_equal(actual, pd.read_csv(path), check_dtype=False,
                                      rtol=1e-7, atol=1e-7, obj=key)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="write to a new folder")
    output.add_argument("--verify", type=Path, help="replay and compare against saved tables")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("choose a new directory; existing results are never overwritten")
    with threadpool_limits(1):
        tables = replay()
    if args.output:
        export(tables, args.output)
    if args.verify:
        verify(tables, args.verify)
        print(f"Verified {len(tables)} research tables.")
    points = tables["points"]
    print(points.loc[points.period == "all", ["delay_slots", "model", "reference",
                                              "mae_mw", "delta_mw"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
