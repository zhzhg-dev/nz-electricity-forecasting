"""Local filesystem contract shared by the CLI, API, desk and collector."""
from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3

from src.config import PATHS


class WriterBusy(RuntimeError):
    """Another process owns this ledger's local writer lock."""


def database():
    configured = os.environ.get("NZ_PILOT_DIR")
    if configured is None:
        return PATHS.interim / "observations" / "pilot.sqlite3"
    folder = Path(configured)
    if not folder.is_absolute():
        raise ValueError("NZ_PILOT_DIR must be an absolute local directory")
    return folder / "pilot.sqlite3"


@contextmanager
def writer(path):
    """Fence duplicate schedulers without holding the observations DB open for writes.

    SQLite releases the lock when the process exits, even if the lock file persists.
    It is a single-filesystem lock, not a lease between hosts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path.with_suffix(".writer.sqlite3"), timeout=0)) as guard:
        try:
            guard.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise WriterBusy("Pilot writer already running for this directory") from exc
            raise
        yield
