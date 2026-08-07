"""Central configuration and project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = ROOT
    config: Path = ROOT / "config" / "config.yaml"
    raw: Path = ROOT / "data" / "raw"
    interim: Path = ROOT / "data" / "interim"
    processed: Path = ROOT / "data" / "processed"
    models: Path = ROOT / "models"
    figures: Path = ROOT / "reports" / "figures"
    reports: Path = ROOT / "reports"

    def create(self) -> None:
        for path in (self.raw, self.interim, self.processed, self.models, self.figures):
            path.mkdir(parents=True, exist_ok=True)


PATHS = ProjectPaths()


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load the single YAML configuration file."""
    with (path or PATHS.config).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
