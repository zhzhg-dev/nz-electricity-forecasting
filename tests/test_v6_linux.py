"""Verify the example Linux service without enabling services or running a worker."""
import json
from contextlib import closing
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

from src.config import PATHS
from src.v6 import handoff, trial, watchdog


def test_pinned_handoff_can_arm_only_the_selected_copy(tmp_path, monkeypatch):
    root, dest = tmp_path/"source", tmp_path/"standby"
    root.mkdir()
    stamp = pd.Timestamp("2026-12-24T10:30Z")
    monkeypatch.setattr(trial.service, "now", lambda: stamp)

    class FakeClock:
        @staticmethod
        def now(tz):
            return stamp.to_pydatetime()

        fromisoformat = staticmethod(watchdog.datetime.fromisoformat)

    monkeypatch.setattr(watchdog, "datetime", FakeClock)
    plan = trial.initialise(root, stamp)
    with closing(trial.service.open_pilot(root/"pilot.sqlite3")):
        trial.emit(root, "started", **plan.fields())
    (root/"STOP").touch()
    key = handoff.export(root, dest)
    pin = handoff.verify(dest, key)["plan_sha256"]
    assert not watchdog.enabled(dest, pin)
    trial.run(dest, False, arm=True)
    assert not watchdog.enabled(root, pin)
    assert not watchdog.enabled(dest, "unrelated")
    assert watchdog.enabled(dest, pin)
    assert json.loads((dest/"activity.jsonl").read_text().splitlines()[-1])["event"] == "armed"
    (dest/"STOP").touch()
    assert not watchdog.enabled(dest, pin)


def test_linux_template_does_not_start_or_unpause_a_trial(tmp_path):
    unit = PATHS.root/"deploy/nz-uni-trial@.service"
    template = unit.read_text(encoding="utf-8")
    assert "ConditionPathExists=!/var/lib/nz-uni/trial/STOP" in template
    assert "User=nz-uni" in template and "Restart=on-failure" in template
    assert "ProtectSystem=strict" in template and "ReadWritePaths=/var/lib/nz-uni/trial" in template
    executable = "/opt/nz-uni/.venv/bin/python"
    assert [line for line in template.splitlines() if line.startswith("Exec")] == [
        f"ExecStart={executable} -m src.v6.watchdog --root /var/lib/nz-uni/trial --plan-sha256 %i"]
    if sys.platform == "linux" and shutil.which("systemd-analyze"):
        # The example installation path doesn't exist on a fresh test machine.
        staged = tmp_path/unit.name
        staged.write_text(template.replace(executable, str(Path(sys.executable).resolve())))
        subprocess.run(["systemd-analyze", "verify", "--man=no", str(staged)],
                       check=True, timeout=20)
