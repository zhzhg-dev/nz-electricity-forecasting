"""One lightweight parent, one existing trial. No scheduler service or stored credentials."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.runtime.state import WriterBusy, writer


def enabled(root, fingerprint):
    if (root/"STOP").exists() or not (root/"pilot.sqlite3").is_file():
        return False
    raw = (root/"plan.json").read_bytes()
    return (hashlib.sha256(raw).hexdigest() == fingerprint
            and datetime.now(timezone.utc) < datetime.fromisoformat(json.loads(raw)["lock_utc"]))


def watch(root, fingerprint):
    if not enabled(root, fingerprint):
        return
    with writer(root/"watchdog.sqlite3"):
        while enabled(root, fingerprint):
            result = subprocess.run([sys.executable, "-m", "src.v6.trial", "supervise",
                                     "--root", str(root)], check=False)
            if not enabled(root, fingerprint):
                break
            # An abnormal exit, or a manual writer still running. Avoid restart storms.
            event = dict(at_utc=datetime.now(timezone.utc).isoformat(), event="recheck",
                         pid=os.getpid(), exit_code=result.returncode, wait_seconds=120)
            with (root/"activity.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(event)+"\n")
            for _ in range(24):
                time.sleep(5)
                if not enabled(root, fingerprint):
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    try:
        watch(args.root, args.plan_sha256)
    except WriterBusy:
        pass


if __name__ == "__main__":
    main()
