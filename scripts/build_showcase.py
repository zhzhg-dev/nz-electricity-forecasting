"""Create the static portfolio replay from the two published V6 ledgers (stdlib only)."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import gzip
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "showcase" / "replay.json"
# Fixed winter examples only: UTC+12 does not require tzdata on Windows.
# All full-period comparisons stay on UTC instants, including both DST changes.
NZST = timezone(timedelta(hours=12))
DATES = ("2026-06-03", "2026-07-01", "2026-08-06")
MODELS = ("seasonal", "v4", "profile", "nhits", "dry", "weather")
PEAK = 1836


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


def build():
    days = {d: dict(date=d, actual=[], nhits=[], seasonal=[], weather=[], dry=[], risk=[], starts=[])
            for d in DATES}
    counts = {p: dict(caught=0, total=0, false=0, missed=0) for p in (10, 20, 30, 50)}
    errors = dict.fromkeys(MODELS, 0.)
    totals = dict(dry=0., weather=0.)
    previous = None
    n = 0
    with (gzip.open(REPORTS / "v6_exposure_predictions.csv.gz", "rt", encoding="utf-8") as prices,
          gzip.open(REPORTS / "v6_mix_predictions.csv.gz", "rt", encoding="utf-8") as risks):
        for point, warning in zip(csv.DictReader(prices), csv.DictReader(risks), strict=True):
            target = datetime.fromisoformat(point["target_start_utc"])
            issue = datetime.fromisoformat(point["issue_utc"])
            actual, risk = float(point["actual_mw"]), float(warning["risk_dynamic"])
            if (any(point[k] != warning[k] for k in ("target_start_utc", "issue_utc"))
                    or target.tzinfo is None or target - issue != timedelta(hours=6)
                    or (previous is not None and target <= previous)
                    or actual != float(warning["actual_mw"]) or not 0 <= risk <= 1):
                raise ValueError(f"Bad replay pair at {target}")
            n += 1
            previous = target
            high = actual >= PEAK
            start = warning["start"] == "True"
            for p, row in counts.items():
                alert = risk >= p / 100
                row["caught"] += alert and start
                row["total"] += start
                row["false"] += alert and not high
                row["missed"] += high and not alert
            for model in MODELS:
                errors[model] += abs(float(point[model + "_mw"]) - actual)
            for model in totals:
                totals[model] += float(point[model + "_nzd"])

            local = target.astimezone(NZST)
            day = days.get(local.date().isoformat())
            if day is not None:
                index = len(day["actual"])
                midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
                if local - midnight != timedelta(minutes=30 * index):
                    raise ValueError(f"Missing or duplicated local half-hour at {local}")
                if start:
                    day["starts"].append(index)
                day["actual"].append(actual)
                day["risk"].append(round(risk, 8))
                for key in ("nhits", "seasonal", "weather", "dry"):
                    day[key].append(round(float(point[key + "_mw"]), 2))
    if any(len(day["actual"]) != 48 for day in days.values()):
        raise ValueError("Incomplete example day")
    return dict(days=list(days.values()), thresholds={str(p): row for p, row in counts.items()},
                summary=check_summary(n, errors, totals, counts[20]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail instead of writing stale data")
    args = parser.parse_args()
    payload = json.dumps(build(), allow_nan=False, separators=(",", ":")) + "\n"
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != payload:
            parser.error("Run python scripts/build_showcase.py to refresh showcase/replay.json")
    else:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_text(payload, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
