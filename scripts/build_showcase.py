"""Create the static portfolio replay from published V6 ledgers and sensitivity scores.

Uses the standard library plus the system's IANA time zones. On Windows, use
the project environment or install the fallback with python -m pip install tzdata.
"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import gzip
import json
from math import isclose, isfinite
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "showcase" / "replay.json"
ARCHIVE = OUTPUT.with_name("archive.json")
LEAD = timedelta(hours=6)
STEP = timedelta(minutes=30)
DATES = ("2026-06-03", "2026-07-01", "2026-08-06")
MODELS = ("seasonal", "v4", "profile", "nhits", "dry", "weather")
PEAK = 1836
GAP_HOURS = (4, 6, 9, 12, 15, 18)
NOWCAST_MAE = ("prior_mae_mw", "seasonal_mae_mw", "p50_mae_mw", "oracle_mae_mw",
               "noise50_mae_mw", "noise100_mae_mw", "bias100_mae_mw")
NOWCAST_BOUNDS = ("noise50_low_mw", "noise50_high_mw")


def nowcast_scores():
    """Publish numeric summaries only, never identifiers or arbitrary CSV columns."""
    with (REPORTS / "nowcast_sensitivity.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {"gap_hours", "n", *NOWCAST_MAE, *NOWCAST_BOUNDS}
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError("Missing or duplicate nowcast columns")
        rows = []
        for gap, source in zip(GAP_HOURS, reader, strict=True):
            if None in source or any(source[k] is None for k in required):
                raise ValueError("Malformed nowcast row")
            row = dict(gap_hours=int(source["gap_hours"]), n=int(source["n"]))
            row.update((k, float(source[k])) for k in (*NOWCAST_MAE, *NOWCAST_BOUNDS))
            if (row["gap_hours"] != gap or row["n"] <= 0
                    or not all(isfinite(v) for v in row.values())
                    or any(row[k] < 0 for k in NOWCAST_MAE)
                    or row["noise50_low_mw"] > row["noise50_high_mw"]):
                raise ValueError(f"Invalid nowcast scores for {gap} h")
            # All gap scenarios use the same targets and weekly comparator.
            if rows and any(row[k] != rows[0][k] for k in ("n", "seasonal_mae_mw")):
                raise ValueError("Inconsistent nowcast comparison sample")
            rows.append(row)
    return rows


def scores(study):
    with (REPORTS / f"v6_{study}.csv").open(encoding="utf-8", newline="") as f:
        return {r["model"]: r for r in csv.DictReader(f) if r["period"] == "Jan–Nov 2026"}


def check_summary(n, errors, totals, primary):
    """Reconcile the entire replay before reusing the published block interval."""
    results = scores("exposure")
    for model in MODELS:
        row = results[model]
        if (n != int(row["matched"]) or n != int(row["scheduled"])
                or not isclose(errors[model] / n, float(row["mae_mw"]))):
            raise ValueError(f"Unreconciled {model} scores")
    for model, total in totals.items():
        if not isclose(total, float(results[model]["exposure_nzd"])):
            raise ValueError(f"Unreconciled {model} exposure")
    baseline = scores("mix")["dynamic"]
    columns = dict(caught="caught", total="starts", false="fp", missed="fn")
    if n != int(baseline["n"]) or primary != {k: int(baseline[v]) for k, v in columns.items()}:
        raise ValueError("Unreconciled 20% warning counts")
    wet = results["weather"]
    return {
        "n": n, "peakMW": PEAK,
        "mae": {k: round(v / n, 2) for k, v in errors.items()},
        "exposure": {
            **{k: round(v, 2) for k, v in totals.items()},
            "delta": round(totals["weather"] - totals["dry"], 2),
            "lo": round(float(wet["lo_nzd"]), 2), "hi": round(float(wet["hi_nzd"]), 2),
        },
    }


def target_grid(zone):
    """Each study begins at local midnight; no predictions cross its boundaries."""
    for start, stop in ((1, 11), (11, 12)):
        target = datetime(2026, start, 1, tzinfo=zone).astimezone(timezone.utc) + LEAD
        end = datetime(2026, stop, 1, tzinfo=zone).astimezone(timezone.utc)
        while target < end:
            yield target
            target += STEP


def build_files():
    try:
        zone = ZoneInfo("Pacific/Auckland")
    except ZoneInfoNotFoundError as exc:
        raise RuntimeError("Missing timezone data: run python -m pip install tzdata") from exc

    archive = {}
    days = {d: dict(date=d, actual=[], nhits=[], seasonal=[], weather=[], dry=[], risk=[], starts=[])
            for d in DATES}
    counts = {p: dict(caught=0, total=0, false=0, missed=0) for p in (10, 20, 30, 50)}
    errors = dict.fromkeys(MODELS, 0.)
    totals = dict(dry=0., weather=0.)
    previous = previous_high = None
    n = 0
    with (gzip.open(REPORTS / "v6_exposure_predictions.csv.gz", "rt", encoding="utf-8") as prices,
          gzip.open(REPORTS / "v6_mix_predictions.csv.gz", "rt", encoding="utf-8") as risks):
        pairs = zip(target_grid(zone), csv.DictReader(prices), csv.DictReader(risks), strict=True)
        for expected, point, warning in pairs:
            target = datetime.fromisoformat(point["target_start_utc"])
            issue = datetime.fromisoformat(point["issue_utc"])
            actual, risk = float(point["actual_mw"]), float(warning["risk_dynamic"])
            if (any(point[k] != warning[k] for k in ("target_start_utc", "issue_utc"))
                    or target != expected or issue != expected - LEAD
                    or actual != float(warning["actual_mw"]) or not 0 <= risk <= 1):
                raise ValueError(f"Bad replay pair at {target}")
            n += 1
            high = actual >= PEAK
            start = warning["start"] == "True"
            if (warning["high"] != str(high) or warning["start"] != str(start)
                    or (start and not high)
                    or (previous == target - STEP and start != (high and not previous_high))):
                raise ValueError(f"Bad warning label at {target}")
            previous, previous_high = target, high
            public_risk = round(risk, 8)
            for p, row in counts.items():
                alert = risk >= p / 100
                if alert != (public_risk >= p / 100):
                    raise ValueError(f"Rounding changes a warning at {target}")
                row["caught"] += alert and start
                row["total"] += start
                row["false"] += alert and not high
                row["missed"] += high and not alert
            for model in MODELS:
                errors[model] += abs(float(point[model + "_mw"]) - actual)
            for model in totals:
                totals[model] += float(point[model + "_nzd"])

            local = target.astimezone(zone)
            date = local.date().isoformat()
            minute = local.hour * 60 + local.minute
            # In elapsed order: the repeated April 02:00s have different offsets.
            archive.setdefault(date, []).append([
                minute, local.utcoffset() // timedelta(hours=1),
                int(actual) if actual.is_integer() else actual,
                round(float(point["nhits_mw"]), 2), round(float(point["seasonal_mw"]), 2),
                public_risk, int(start),
            ])
            day = days.get(date)
            if day is not None:
                index = len(day["actual"])
                if minute != index * 30:
                    raise ValueError(f"Missing or duplicated local half-hour at {local}")
                if start:
                    day["starts"].append(index)
                day["actual"].append(actual)
                day["risk"].append(public_risk)
                for key in ("nhits", "seasonal", "weather", "dry"):
                    day[key].append(round(float(point[key + "_mw"]), 2))
    if any(len(day["actual"]) != 48 for day in days.values()):
        raise ValueError("Incomplete example day")
    replay = dict(days=list(days.values()), thresholds={str(p): row for p, row in counts.items()},
                  summary=check_summary(n, errors, totals, counts[20]), nowcast=nowcast_scores())
    return replay, {"days": archive}


def build():
    """Backwards-compatible small snapshot for the featured examples."""
    return build_files()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail instead of writing stale data")
    args = parser.parse_args()
    for path, data in zip((OUTPUT, ARCHIVE), build_files(), strict=True):
        payload = json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
        if path.is_file() and path.read_text(encoding="utf-8") == payload:
            continue
        if args.check:
            parser.error(f"Run python scripts/build_showcase.py to refresh showcase/{path.name}")
        path.parent.mkdir(exist_ok=True)
        path.write_text(payload, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
