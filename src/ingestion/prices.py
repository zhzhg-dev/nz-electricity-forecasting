"""Command-line entry point for official EMI price data."""

from __future__ import annotations

from src.config import PATHS, load_config
from src.ingestion.emi import download_prices, load_prices


def main() -> None:
    config = load_config()
    PATHS.create()
    path = download_prices(config, PATHS.raw)
    frame = load_prices(path, config["data"]["region_id"], config["project"]["timezone"])
    frame.to_csv(PATHS.interim / "prices.csv", index=False)
    print(f"Saved {len(frame):,} price rows to {PATHS.interim / 'prices.csv'}")


if __name__ == "__main__":
    main()
