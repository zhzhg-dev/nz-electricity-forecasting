"""Six-hour NZ Demand Trends hierarchy: blocked replay, no live dispatch.

Each of eight base forecasters sees only its own past. The three non-leaves
are arithmetic sums of EMI zones, NOT independently observed grid totals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from src.config import PATHS, load_config
from src.ingestion.emi import download_demand
from src.models.demand_v2 import SLOT, boundary
from src.models.forward import block_bounds
from src.models.regional_study import REGIONS, SNAPSHOT, check_panel, file_hash, freeze_panel, read_panel
from src.models.registry import HISTORY
from src.v4.features import design

PANEL_2026 = SNAPSHOT.with_name("v5_hierarchy_2026.csv.gz")
ROWS = PATHS.reports / "v5_hierarchy_predictions.csv.gz"
METRICS = PATHS.reports / "v5_hierarchy.csv"
CHECKS = PATHS.reports / "v5_hierarchy_checks.csv"
RECORD = PATHS.reports / "v5_hierarchy.json"

NODES = ("TOTAL", "NI", "SI", *REGIONS)
GROUPS = {"TOTAL": REGIONS, "NI": REGIONS[:3], "SI": REGIONS[3:]}
S = np.array([[int(z in GROUPS.get(node, (node,))) for z in REGIONS] for node in NODES], float)
LEAD = 12  # start of target interval in half-hours after nominal issue
DELAYS = (1, 5)
TEST_START = boundary("2026-01-01")
TEST_END = boundary("2026-12-01")
CAL_START = boundary("2025-01-01")
BUFFER = pd.Timedelta(days=7)
MODEL = dict(max_iter=135, max_leaf_nodes=24, learning_rate=.08, l2_regularization=1.,
             min_samples_leaf=50, random_state=315, early_stopping=False)
METHODS = ("independent", "bottom_up", "mint")


def freeze_new_panel(output: Path):
    """Optional fresh export to a new path. Never silently revise the replay."""
    if output.suffixes[-2:] != [".csv", ".gz"]:
        raise ValueError("Use a new .csv.gz destination")
    if output.exists() or output.with_suffix(".manifest.json").exists():
        raise FileExistsError(output)
    cfg = load_config()
    cfg["data"].update(start_date="2026-01-01", end_date="2026-11-30")
    with TemporaryDirectory() as tmp:
        raw = download_demand(cfg, Path(tmp))
        freeze_panel(raw, output)


def read_zones():
    parts = []
    for path in (SNAPSHOT, PANEL_2026):
        panel, _ = read_panel(path)
        meta = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        if meta["unit"] != "MW" or "RegionType=ZONE" not in meta["source"]["source_url"]:
            raise ValueError("Expected Demand Trends zone MW")
        parts.append(panel)
    zones = pd.concat(parts)
    check_panel(zones)
    expected = pd.date_range(boundary("2023-01-01"), TEST_END, inclusive="left", freq=SLOT)
    if not zones.index.equals(expected):
        raise ValueError("Unexpected replay boundaries")
    return zones


def aggregate(zones: pd.DataFrame):
    """Never treat a missing child as zero, or contaminate the other island."""
    check_panel(zones)
    out = zones.copy()
    for name, members in GROUPS.items():
        out[name] = zones[list(members)].sum(axis=1, min_count=len(members))
    return out[list(NODES)]


def partitions(panel, delay):
    """Common eligible origins. Do not filter the test set based on forecast errors."""
    if delay not in DELAYS:
        raise ValueError("Unsupported delay")
    i = np.arange(HISTORY, len(panel)-LEAD)
    t = panel.index[i+LEAD]
    y = panel.to_numpy()
    eligible = np.isfinite(y[i+LEAD]).all(axis=1) & np.isfinite(y[i-delay-1]).all(axis=1)
    train = t + SLOT + BUFFER <= CAL_START
    calibration = (panel.index[i] >= CAL_START) & (t + SLOT + BUFFER <= TEST_START - LEAD*SLOT)
    test = (t >= TEST_START) & (t < TEST_END)
    if not eligible[test].all() or not test.any():
        raise ValueError("Do not silently drop incomplete evaluation windows")
    return i[train & eligible], i[calibration & eligible], i[test]


def base_forecast(series, training, later, delay):
    """Direct residual model fitted on training labels only."""
    x = design(series, training, LEAD, delay)
    z = design(series, later, LEAD, delay)
    model = HistGradientBoostingRegressor(**MODEL)
    model.fit(x, series.to_numpy()[training+LEAD] - x.ramp.to_numpy())
    return z.ramp.to_numpy() + model.predict(z)


def projection(errors):
    """Use shrunk correlation, retaining the individual error scales."""
    e = np.asarray(errors, dtype=float)
    if (e.ndim != 2 or e.shape[1] != len(NODES) or e.shape[0] <= len(NODES)
            or not np.isfinite(e).all()):
        raise ValueError("Need finite pre-test residuals for every node")
    scales = e.std(axis=0)
    if (scales <= 0).any():
        raise ValueError("Constant series of errors")
    lw = LedoitWolf().fit(e / scales)
    covariance = lw.covariance_ * np.outer(scales, scales)
    precision_s = np.linalg.solve(covariance, S)
    g = np.linalg.solve(S.T @ precision_s, precision_s.T)
    return g, float(lw.shrinkage_)


def coherence(values):
    """Maximum absolute imbalance in MW for each parent equation."""
    x = np.asarray(values)
    if x.ndim != 2 or x.shape[1] != len(NODES) or not np.isfinite(x).all() or not len(x):
        raise ValueError("Invalid hierarchy matrix")
    diff = np.column_stack([x[:, 0] - x[:, 1:3].sum(1), x[:, 1] - x[:, 3:6].sum(1),
                            x[:, 2] - x[:, 6:8].sum(1)])
    return np.max(np.abs(diff), axis=0)


def reconcile(panel, delay):
    training, cal, test = partitions(panel, delay)
    later = np.concatenate([cal, test])
    base = np.column_stack([base_forecast(panel[node], training, later, delay) for node in NODES])
    residuals = panel.to_numpy()[cal+LEAD] - base[:len(cal)]
    g, shrinkage = projection(residuals)
    independent = base[len(cal):]
    values = dict(actual=panel.to_numpy()[test+LEAD], independent=independent,
                  bottom_up=independent[:, 3:] @ S.T, mint=(independent @ g.T) @ S.T)
    for name, matrix in values.items():
        if (matrix < 0).any() or (coherence(matrix).max() > 1e-7 and name != "independent"):
            raise ValueError(f"Invalid or incoherent {name}")
    rows = pd.DataFrame({
        "issue_utc": panel.index[test].repeat(len(NODES)),
        "target_start_utc": panel.index[test+LEAD].repeat(len(NODES)),
        "horizon_hours": LEAD // 2, "delay_slots": delay,
        "node": np.tile(NODES, len(test)),
        **{k+"_mw": a.ravel() for k, a in values.items()},
    })
    metadata = {
        "delay_slots": delay, "training_n": len(training), "calibration_n": len(cal),
        "training_latest_end_utc": (panel.index[training[-1]+LEAD]+SLOT).isoformat(),
        "calibration_first_issue_utc": panel.index[cal[0]].isoformat(),
        "calibration_latest_end_utc": (panel.index[cal[-1]+LEAD]+SLOT).isoformat(),
        "test_first_issue_utc": panel.index[test[0]].isoformat(),
        "shrinkage": shrinkage, "leaf_projection": g.tolist(),
    }
    return rows, metadata


def score(rows):
    metrics, checks = [], []
    if (set(rows.node) != set(NODES) or set(rows.delay_slots) != set(DELAYS)
            or not (rows.horizon_hours == LEAD/2).all()
            or not (rows.issue_utc + LEAD*SLOT == rows.target_start_utc).all()):
        raise ValueError("Unexpected nodes, lead or target times")
    for delay, df in rows.groupby("delay_slots", sort=True):
        check = {"delay_slots": delay, "n": df.issue_utc.nunique()}
        for key in ("actual", *METHODS):
            wide = df.pivot(index="issue_utc", columns="node", values=key+"_mw")
            gaps = coherence(wide[list(NODES)])
            check[key+"_gap_mw"] = gaps.max()
            if key != "independent" and gaps.max() > 1e-5:
                raise ValueError(f"Incoherent saved {key} values")
        checks.append(check)
        for node in NODES:
            group = df.loc[df.node == node].sort_values("issue_utc")
            actual = group.actual_mw.to_numpy()
            losses = {k: np.abs(group[k+"_mw"].to_numpy() - actual) for k in METHODS}
            delta = losses["mint"] - losses["independent"]
            lo, hi = block_bounds(group.target_start_utc, delta)
            vs_bu = losses["mint"] - losses["bottom_up"]
            bu_lo, bu_hi = block_bounds(group.target_start_utc, vs_bu)
            metrics.append({"delay_slots": delay, "node": node, "n": len(group),
                            **{k+"_mae": v.mean() for k, v in losses.items()},
                            "mint_delta": delta.mean(), "mint_lo": lo, "mint_hi": hi,
                            "mint_minus_bu": vs_bu.mean(), "vs_bu_lo": bu_lo, "vs_bu_hi": bu_hi,
                            "mint_bias": (group.mint_mw - actual).mean(),
                            "mint_rmse": np.sqrt((losses["mint"]**2).mean())})
    return pd.DataFrame(metrics), pd.DataFrame(checks)


def run():
    panel = aggregate(read_zones())
    with threadpool_limits(limits=1):
        results = [reconcile(panel, delay) for delay in DELAYS]
    rows = pd.concat([x for x, _ in results], ignore_index=True)
    rows.to_csv(ROWS, index=False, lineterminator="\n", float_format="%.8f",
                compression={"method": "gzip", "mtime": 0, "compresslevel": 5})
    metrics, checks = score(rows)
    for frame, path in [(metrics, METRICS), (checks, CHECKS)]:
        frame.to_csv(path, index=False, float_format="%.9f", lineterminator="\n")
        print(frame.round(3).to_string(index=False))
    record = {
        "nodes": NODES, "sum_matrix": S.tolist(), "horizon_hours": LEAD // 2,
        "buffer_days": BUFFER.days, "model": MODEL, "scenarios": [m for _, m in results],
        "sha256": {p.name: file_hash(p) for p in (SNAPSHOT, PANEL_2026, ROWS)},
    }
    RECORD.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-new-panel", type=Path, help="Download only, to a new .csv.gz file")
    options = parser.parse_args()
    if options.freeze_new_panel:
        freeze_new_panel(options.freeze_new_panel)
    else:
        run()
