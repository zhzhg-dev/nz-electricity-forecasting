"""Command-line entry point for official EMI electricity data."""

from __future__ import annotations

from src.config import PATHS, load_config
from src.ingestion.emi import download_demand, load_demand


def main() -> None:
    config = load_config()
    PATHS.create()
    path = download_demand(config, PATHS.raw)
    frame = load_demand(path, config["data"]["region_id"], config["project"]["timezone"])
    frame.to_csv(PATHS.interim / "demand.csv", index=False)
    print(f"Saved {len(frame):,} demand rows to {PATHS.interim / 'demand.csv'}")


if __name__ == "__main__":
    main()
