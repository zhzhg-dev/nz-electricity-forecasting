"""Local and container entry point. No network unless 'once' or 'run' is explicit."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from src.runtime import checks, transfer
from src.runtime.audit import audit
from src.runtime.state import writer
from src.v5 import service


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check numeric models and local state offline")
    commands.add_parser("once", help="Fetch public EMI now and attempt one issue")
    schedule = commands.add_parser("run", help="Foreground half-hourly collector; Ctrl+C to stop")
    schedule.add_argument("--days", type=int, help="Limit to 1–365 elapsed days; otherwise continuous")
    commands.add_parser("status", help="Read 30-day delivery and matured outcome statistics")
    report = commands.add_parser("audit", help="Distinguish missing logs from late inputs")
    report.add_argument("--days", type=int, default=7)
    drill = commands.add_parser("rehearse", help="Verify transfer via a temporary second location")
    drill.add_argument("--demo", action="store_true", help="Use an isolated synthetic ledger")
    for action, hint in (("backup", "Create private snapshot"), ("verify", "Validate snapshot"),
                         ("restore", "Install snapshot in a new state directory")):
        commands.add_parser(action, help=hint).add_argument("archive", type=Path)
    return parser.parse_args(argv)


def execute(args):
    path = service.DATABASE
    op = args.command
    if op == "doctor":
        return checks.doctor(path)
    if op == "rehearse":
        return checks.rehearse(path, demo=args.demo)
    if op in ("once", "run"):
        from src.v5.collector import collect
        return collect(loop=op == "run", days=getattr(args, "days", None))
    if op in ("status", "audit"):
        if not path.is_file():
            raise FileNotFoundError("No pilot ledger in NZ_PILOT_DIR or default directory")
        with closing(service.read_pilot(path)) as db:
            db.execute("BEGIN")
            instant = service.now()
            return audit(db, instant, args.days) if op == "audit" else service.status(db, instant)
    if not args.archive.name.endswith(".pilot.zip"):
        raise ValueError("Use a private *.pilot.zip path outside version control")
    if op == "verify":
        return transfer.inspect_snapshot(args.archive)
    if op == "backup":
        return transfer.backup(path, args.archive)
    if op == "restore":
        with writer(path):
            return transfer.restore(args.archive, path)
    raise ValueError("Unknown operation")


def main(argv=None):
    try:
        result = execute(arguments(argv))
        if result is not None:
            print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, RuntimeError, sqlite3.Error, OSError) as exc:
        print(f"Pilot error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
