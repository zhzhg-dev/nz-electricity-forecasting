"""One-command reproducible project pipeline."""

from __future__ import annotations

import argparse

from src.config import PATHS, load_config
from src.features.build_features import build_and_save_features
from src.ingestion.emi import download_demand, download_prices, load_demand, load_prices
from src.ingestion.weather import download_weather, load_weather
from src.models.train_demand import train_demand_models
from src.models.analysis import build_analysis_reports
from src.models.train_spike import train_spike_models
from src.preprocessing.cleaning import build_aligned_dataset
from src.utils.logging import configure_logging
from src.visualization.plots import create_all_figures


def run_data() -> None:
    config = load_config()
    PATHS.create()
    timezone = config["project"]["timezone"]
    region = config["data"]["region_id"]
    load_demand(download_demand(config, PATHS.raw), region, timezone).to_csv(
        PATHS.interim / "demand.csv", index=False
    )
    load_prices(download_prices(config, PATHS.raw), region, timezone).to_csv(
        PATHS.interim / "prices.csv", index=False
    )
    load_weather(download_weather(config, PATHS.raw)).to_csv(
        PATHS.interim / "weather.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["data", "features", "train", "report", "replay", "forward", "all"])
    args = parser.parse_args()
    PATHS.create()
    configure_logging(PATHS.reports / "run.log")
    if args.stage in {"forward", "all"}:
        from src.models.forward import run as run_forward

        run_forward()
    if args.stage in {"replay", "all"}:
        from src.models.demand_v2 import run

        snapshots = PATHS.root / "data/snapshots"
        run(snapshots / "uni_demand_2023_2025.csv.gz", snapshots / "uni_demand_2026_jan_oct.csv.gz")
    if args.stage in {"data", "all"}:
        run_data()
    if args.stage in {"features", "all"}:
        build_aligned_dataset()
        build_and_save_features()
    if args.stage in {"train", "all"}:
        train_demand_models()
        train_spike_models()
    if args.stage in {"report", "all"}:
        build_analysis_reports()
        create_all_figures()


if __name__ == "__main__":
    main()
