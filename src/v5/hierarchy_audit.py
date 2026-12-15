"""Audit aggregate definitions and historical revisions; no forecasting inputs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.config import PATHS, load_config
from src.ingestion.emi import _download_report, _localize_market_time, _read_emi_report
from src.models.demand_v2 import SLOT, ZONE
from src.models.forward import history
from src.models.regional_study import file_hash, read_panel
from src.v5.hierarchy import PANEL_2026, TEST_START, TEST_END

OBSERVED = PANEL_2026.with_name("v5_hierarchy_observed.csv.gz")
AUDIT = PATHS.reports / "v5_hierarchy_audit.json"
GRID = pd.date_range(TEST_START, TEST_END, inclusive="left", freq=SLOT)


def validate(series):
    if (not series.index.equals(GRID) or not np.isfinite(series).all() or (series < 0).any()):
        raise ValueError("Incomplete or invalid comparison panel")


def freeze_observed(output):
    """Download the same report at NZ level, solely to measure rounding discrepancies."""
    if output.suffixes[-2:] != [".csv", ".gz"]:
        raise ValueError("Use a new .csv.gz destination")
    if output.exists() or output.with_suffix(".manifest.json").exists():
        raise FileExistsError(output)
    cfg = load_config()["data"]
    with TemporaryDirectory() as tmp:
        raw = _download_report(cfg["emi_base_url"], cfg["demand_report_code"],
                               dict(DateFrom="20260101", DateTo="20261130", RegionType="NZ",
                                    TimeScale="TP", Show="Gwh"), Path(tmp)/"nz.csv")
        source = json.loads(raw.with_suffix(".csv.metadata.json").read_text(encoding="utf-8"))
        data = _read_emi_report(raw)
        if "Region ID" in data and set(data["Region ID"]) != {"NZ"}:
            raise ValueError("Unexpected national region codes: " + str(data["Region ID"].unique()))
        values = pd.Series(pd.to_numeric(data["Demand (GWh)"]).to_numpy() * 2000.,
                           index=_localize_market_time(data["Period start"], ZONE), name="observed_mw")
        validate(values)
        values.to_csv(output, index_label="timestamp_utc", float_format="%.17g", lineterminator="\n",
                      compression={"method":"gzip", "mtime":0})
    meta = {"source": source, "unit": "MW", "region": "NZ", "sha256": file_hash(output)}
    output.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")


def audit():
    meta = json.loads(OBSERVED.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    if (meta["sha256"] != file_hash(OBSERVED) or meta["unit"] != "MW" or meta["region"] != "NZ"
            or "RegionType=NZ" not in meta["source"]["source_url"]):
        raise ValueError("Unexpected national reference")
    observed = pd.read_csv(OBSERVED, index_col="timestamp_utc", parse_dates=["timestamp_utc"],
                           float_precision="round_trip").observed_mw
    zones, _ = read_panel(PANEL_2026)
    total = zones.sum(axis=1, min_count=5)
    prior = history(PANEL_2026.parent).reindex(GRID)
    for series in (observed, prior, total):
        validate(series)
    differences = {"zone_sum_minus_nz": total - observed, "uni_minus_earlier_vintage": zones.UNI - prior}
    return {name: dict(n=len(x), changed=int((x.abs() > 1e-6).sum()), bias_mw=float(x.mean()),
                       mae_mw=float(x.abs().mean()), max_abs_mw=float(x.abs().max()))
            for name, x in differences.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-observed", type=Path, help="Download only, to a new .csv.gz file")
    options = parser.parse_args()
    if options.freeze_observed:
        freeze_observed(options.freeze_observed)
    else:
        record = json.dumps(audit(), indent=2)
        AUDIT.write_text(record+"\n", encoding="utf-8")
        print(record)
