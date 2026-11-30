"""Compare UNI-only and five-zone direct load forecasts on matched UNI timestamps."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from src.config import PATHS
from src.ingestion.emi import load_demand
from src.models.demand_v2 import SLOT, ZONE, boundary


REGIONS = ("UNI", "CNI", "LNI", "USI", "LSI")
HOURS = (1, 6, 24)
FOLDS = (("2024-07-01", "2025-01-01"), ("2025-01-01", "2025-07-01"))
SNAPSHOT = PATHS.root / "data/snapshots/five_zone_demand_2023_2025.csv.gz"


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_panel(panel):
    if list(panel.columns) != list(REGIONS) or panel.empty:
        raise ValueError("Expected UNI, CNI, LNI, USI and LSI in one non-empty snapshot")
    index = panel.index
    grid = pd.date_range(index.min(), index.max(), freq="30min")
    if index.hasnans or not index.equals(grid) or not index.floor("30min").equals(index):
        raise ValueError("Demand panel must have one ordered UTC row per half-hour")
    if np.isinf(panel.to_numpy()).any() or (panel < 0).any().any() or panel.count().eq(0).any():
        raise ValueError("Invalid regional load values")


def read_raw(raw):
    series = {}
    for zone in REGIONS:
        rows = load_demand(raw, zone, ZONE).set_index("timestamp_utc")
        if rows.empty or rows.index.has_duplicates:
            raise ValueError(f"Missing or duplicate raw periods for {zone}")
        series[zone] = rows["demand_mw"]
    panel = pd.DataFrame(series).sort_index()
    check_panel(panel)
    return panel


def freeze_panel(raw, output):
    """Make an offline portable snapshot from the raw EMI export and its receipt."""
    source = json.loads(raw.with_suffix(raw.suffix + ".metadata.json").read_text(encoding="utf-8"))
    if source["sha256"] != file_hash(raw) or source["bytes"] != raw.stat().st_size:
        raise ValueError("Raw EMI file does not match its download receipt")
    panel = read_raw(raw)
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output, index_label="timestamp_utc", lineterminator="\n", float_format="%.17g",
                 compression={"method": "gzip", "mtime": 0, "compresslevel": 9})
    meta = {"schema": "emi-five-zone-demand-v1", "regions": list(REGIONS), "unit": "MW",
            "time": "UTC period start; half-hour average MW = GWh * 2000", "rows": len(panel),
            "first_utc": panel.index[0].isoformat(), "last_utc": panel.index[-1].isoformat(),
            "missing_by_zone": {z: int(panel[z].isna().sum()) for z in REGIONS},
            "sha256": file_hash(output), "source": source}
    output.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def read_panel(path):
    if path.suffix != ".gz":
        return read_raw(path), file_hash(path)
    meta = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    if meta.get("schema") != "emi-five-zone-demand-v1" or meta["sha256"] != file_hash(path):
        raise ValueError("Regional snapshot failed schema or SHA-256 verification")
    panel = pd.read_csv(path, index_col="timestamp_utc", float_precision="round_trip")
    panel.index = pd.to_datetime(panel.index, utc=True, errors="raise")
    check_panel(panel)
    if (len(panel) != meta["rows"] or list(panel.columns) != meta["regions"]
            or panel.isna().sum().to_dict() != meta["missing_by_zone"]):
        raise ValueError("Regional snapshot failed manifest row, region or missing-value checks")
    return panel, meta["source"]["sha256"]


def region_examples(series: pd.Series, region: str):
    """Raw (unscaled) past-load and deterministic predictors plus direct targets."""
    y = series.sort_index().asfreq("30min")
    x = pd.DataFrame(index=y.index)
    for lag in (1, 2, 3, 4, 7, 13, 25, 48, 49, 96, 336, 337):
        x[f"load_lag_{lag}"] = y.shift(lag)
    latest = y.shift(1)
    for window in (6, 48, 336):
        x[f"load_mean_{window}"] = latest.rolling(window, min_periods=window // 2).mean()
    targets = {}
    holiday_set = holidays.country_holidays("NZ", years=range(y.index[0].year, y.index[-1].year + 2))
    for hours in HOURS:
        steps = hours * 2
        target_time = (x.index + steps * SLOT).tz_convert(ZONE)
        angle = 2 * np.pi * (target_time.hour + target_time.minute / 60) / 24
        x[f"sin_hour_{hours}"], x[f"cos_hour_{hours}"] = np.sin(angle), np.cos(angle)
        x[f"weekend_{hours}"] = (target_time.dayofweek >= 5).astype(float)
        x[f"holiday_{hours}"] = [float(day in holiday_set) for day in target_time.date]
        # Last week's level at the same target instant is already known at issuance.
        x[f"load_weekly_{hours}"] = y.shift(336 - steps)
        targets[hours] = y.shift(-steps)
    issue_local = x.index.tz_convert(ZONE)
    angle = 2 * np.pi * issue_local.dayofyear / 365.25
    x["sin_year"], x["cos_year"] = np.sin(angle), np.cos(angle)
    for name in REGIONS:
        x[f"region_{name}"] = float(name == region)
    return x, pd.DataFrame(targets, index=y.index)


def prepare_region(series, examples, start, stop):
    """One fold; normalize using only load already completed at its start."""
    x, y = examples
    end = y.index + pd.Timedelta(hours=max(HOURS)) + SLOT
    complete = x.notna().all(axis=1) & y.notna().all(axis=1)
    train = complete & (end <= start)
    test = complete & (x.index >= start) & (end <= stop)
    past = series[series.index + SLOT <= start]
    mean, scale = float(past.mean()), float(past.std(ddof=0))
    if not np.isfinite(scale) or scale <= 0 or not train.any() or not test.any():
        raise ValueError("Insufficient training or evaluation history for a zone")
    x = x.copy()
    loads = [col for col in x if col.startswith("load_")]
    x[loads] = (x[loads] - mean) / scale
    return (x[train], (y[train] - mean) / scale, x[test], y[test], mean, scale)


def forecast(x, y, evaluation, model):
    if model == "histgb":
        preds = []
        for j in range(y.shape[1]):
            reg = HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=31, learning_rate=0.08,
                l2_regularization=0.2, early_stopping=False, random_state=42,
            )
            preds.append(reg.fit(x, y[:, j]).predict(evaluation))
        return np.column_stack(preds)
    # Approximately equal optimizer updates per epoch in single and pooled groups.
    reg = MLPRegressor(
        hidden_layer_sizes=(48, 24), activation="relu", batch_size=int(np.ceil(len(x) / 96)),
        learning_rate_init=0.002, alpha=0.001, solver="adam", max_iter=20,
        early_stopping=False, n_iter_no_change=21, random_state=42,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        return reg.fit(x, y).predict(evaluation)


def run(input_path: Path, output_path: Path):
    panel_data, sha = read_panel(input_path)
    series = {r: panel_data[r] for r in REGIONS}
    examples = {region: region_examples(s, region) for region, s in series.items()}
    results = []
    with threadpool_limits(limits=2):
        for start_day, stop_day in FOLDS:
            start, stop = boundary(start_day), boundary(stop_day)
            fold = {r: prepare_region(series[r], examples[r], start, stop) for r in REGIONS}
            _, _, x_test, actual, mean, scale = fold["UNI"]
            for panel, regions in (("UNI", ("UNI",)), ("five_zones", REGIONS)):
                train_x = pd.concat([fold[r][0] for r in regions]).to_numpy(dtype=np.float32)
                train_y = pd.concat([fold[r][1] for r in regions]).to_numpy(dtype=np.float32)
                for model in ("histgb", "mlp"):
                    estimates = forecast(train_x, train_y, x_test.to_numpy(dtype=np.float32), model)
                    errors = np.abs(estimates * scale + mean - actual.to_numpy())
                    for i, horizon in enumerate(HOURS):
                        results.append({
                            "start_nz": start_day, "stop_nz_exclusive": stop_day,
                            "panel": panel, "model": model, "horizon_hours": horizon,
                            "train_rows": len(train_x), "uni_scored_origins": len(actual),
                            "mae_mw": float(errors[:, i].mean()),
                            "rmse_mw": float(np.sqrt(np.mean(errors[:, i] ** 2))),
                            "source_sha256": sha,
                        })
                    print(start_day, panel, model, np.round(errors.mean(axis=0), 2), flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False, float_format="%.6f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SNAPSHOT,
                        help="Pinned five-zone .csv.gz with sidecar, or original EMI demand CSV")
    parser.add_argument("--output", type=Path, default=PATHS.reports / "regional_study.csv")
    parser.add_argument("--freeze-source", type=Path, help="Freeze an original EMI CSV with download receipt and exit")
    parser.add_argument("--snapshot-output", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    if args.freeze_source:
        if not args.snapshot_output.name.endswith(".csv.gz"):
            parser.error("--snapshot-output must end in .csv.gz")
        freeze_panel(args.freeze_source, args.snapshot_output)
    else:
        run(args.input, args.output)
