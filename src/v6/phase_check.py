"""Read-only ceilings for this fixed trial, not a release decision or a new schedule."""
import argparse
from contextlib import closing
import json
from pathlib import Path

from src.ingestion.vintages import utc
from src.models.demand_v2 import SLOT, ZONE
from src.v5 import service
from src.v6 import trial


def _gate(maximum, planned, percent):
    required = (planned*percent+99)//100
    return dict(required=required, maximum=maximum, ceiling_fraction=maximum/planned,
                shortfall=max(0, required-maximum), attainable=maximum >= required)


def summarize(report, *, mature_eligible=None):
    """Count only official issues. A bare trial report gives an optimistic pair bound.

    Without the mature eligible count, treat every unpaired eligible forecast
    as pending if there is room for it among the not-yet-mature issues.
    """
    phase = report["phase"]
    if phase == "not_started":
        return dict(phase=phase, release="hold")
    planned = report["planned"]
    elapsed, eligible = (report["delivery"][k] for k in ("scheduled", "eligible"))
    matured, paired = report["matured"], report["paired"]
    if not (0 < planned and 0 <= paired <= matured <= elapsed <= planned
            and paired <= eligible <= elapsed):
        raise ValueError("inconsistent_trial_counts")
    pending = min(eligible-paired, elapsed-matured)
    missing = None
    if mature_eligible is not None:
        if not paired <= mature_eligible <= min(matured, eligible) or eligible-mature_eligible > pending:
            raise ValueError("inconsistent_mature_eligible")
        pending = eligible-mature_eligible
        missing = mature_eligible-paired

    remaining = planned-elapsed
    on_time = _gate(eligible+remaining, planned, 99)
    final_paired = _gate(paired+pending+remaining, planned, 95)
    possible = on_time["attainable"] and final_paired["attainable"]
    last, lock = utc(report["last_issue_utc"]), utc(report["lock_utc"])

    def nz(t):
        return t.tz_convert(ZONE).isoformat()

    # Follow-up still polls EMI, but issues no forecasts and does not collect grid inputs.
    calendar = dict(last_issue_nz=nz(last), first_uncovered_issue_nz=nz(last+SLOT),
                    first_uncovered_issue_window_opens_nz=nz(last+SLOT-trial.MARGIN),
                    final_lock_nz=nz(lock), first_uncovered_observation_nz=nz(lock+SLOT),
                    first_uncovered_observation_window_opens_nz=nz(lock+SLOT-trial.MARGIN))
    return dict(as_of_utc=report["as_of_utc"], phase=phase, release="hold",
                diagnostic_only=not possible, planned=planned, elapsed=elapsed, remaining=remaining,
                eligible=eligible, matured=matured, paired=paired, missing_locked_labels=missing,
                on_time=on_time, final_paired=final_paired, calendar=calendar)


def check(root, stamp=None):
    """Read the original plan and ledger without starting a writer or probing an endpoint."""
    if not (root/"plan.json").is_file():
        if (root/"pilot.sqlite3").exists():
            raise ValueError("missing_trial_plan")
        return summarize({"phase": "not_started"})
    plan = trial.load_plan(root)
    report = trial.report(root, plan, service.now() if stamp is None else utc(stamp))
    # Eligible issues in this already-elapsed prefix are immutable. Count them
    # separately: a missing locked label cannot be repaired by a late revision.
    end = plan.first+(report["matured"]-1)*SLOT
    with closing(service.read_pilot(root/"pilot.sqlite3")) as db:
        mature_eligible = db.execute(
            "SELECT count(*) FROM outlook WHERE issue BETWEEN ? AND ? AND status IN (?,?)",
            (plan.first.value, end.value, *service.ALLOWED)).fetchone()[0]
    return summarize(report, mature_eligible=mature_eligible)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.ROOT)
    args = parser.parse_args(argv)
    print(json.dumps(check(args.root), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
