"""CPU-only N-HiTS point replay. Numerical arrays only; no pickle or torch import."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import SLOT
from src.models.v4_deep_data import DELAYS, HISTORY, LEADS, LOOKBACK, Inputs, calendar

WEIGHTS = PATHS.models/"v5_nhits.npz"
MANIFEST = WEIGHTS.with_suffix(".json")
SEEDS = (42, 314, 2718)
MAX_ERROR_MW = .005
FORMAT = "v5-nhits-12x2-96-23-f32"
ERF = np.frompyfunc(math.erf, 1, 1)


def _decode(raw):
    shapes = {}
    for seed in SEEDS:
        for block, widths in (("coarse", (120, 96, 96, 32)), ("fine", (260, 96, 96, 17))):
            for number, left, right in zip((0, 3, 5), widths, widths[1:]):
                prefix = f"{seed}.{block}.net.{number}"
                shapes[prefix+".weight"] = (right, left)
                shapes[prefix+".bias"] = (right,)
    with np.load(io.BytesIO(raw), allow_pickle=False) as weights:
        if set(weights.files) != set(shapes) or len(weights.files) != len(shapes):
            raise ValueError("Unexpected network parameters")
        result = {}
        for name, shape in shapes.items():
            a = weights[name]
            if a.shape != shape or a.dtype != np.dtype("float32") or not np.isfinite(a).all():
                raise ValueError(f"Invalid parameter {name}")
            a.setflags(write=False)
            result[name] = a
    return result


@lru_cache(maxsize=1)
def load_weights(weights=WEIGHTS, manifest=MANIFEST):
    """Trusted release, verified on first use; restart the service to change it."""
    raw = weights.read_bytes()
    meta = json.loads(manifest.read_bytes())
    if (meta.get("format") != FORMAT or hashlib.sha256(raw).hexdigest() != meta.get("sha256")
            or meta.get("seeds") != list(SEEDS)):
        raise ValueError("N-HiTS artifact mismatch")
    return _decode(raw)


@lru_cache(maxsize=1)
def weight_version():
    load_weights()
    return json.loads(MANIFEST.read_bytes())["sha256"]


def _interpolate(x, count, positions=None):
    """Linear interpolation with endpoints aligned, matching the training layers."""
    idx = np.arange(count) if positions is None else positions
    where = idx.astype("f4") * np.float32((x.shape[1]-1)/(count-1))
    left = np.floor(where).astype(int).clip(max=x.shape[1]-1)
    right = np.minimum(left+1, x.shape[1]-1)
    frac = where - left.astype("f4")
    return x[:, left]*(1-frac) + x[:, right]*frac


def _block(past, known, weights, seed, name, pool):
    pooled = past.reshape(len(past), -1, pool).mean(axis=2)
    x = np.concatenate([pooled, known.reshape(len(known), -1)], axis=1)
    for layer in (0, 3, 5):
        prefix = f"{seed}.{name}.net.{layer}"
        x = x @ weights[prefix+".weight"].T + weights[prefix+".bias"]
        if layer != 5:
            # Exact GELU, not its tanh approximation.
            x = (.5*x) * (1 + ERF(x/np.float32(math.sqrt(2))).astype("f4"))
    return x


def estimates(data, weights):
    """Averaged MW points; constant scaling is part of the format contract."""
    points = []
    for seed in SEEDS:
        coarse = _block(data.past, data.known, weights, seed, "coarse", 12)
        past = data.past - _interpolate(coarse[:, 4:], LOOKBACK)
        fine = _block(past, data.known, weights, seed, "fine", 2)
        total = (_interpolate(coarse[:, :4], 48, LEADS-1)
                 + _interpolate(fine, 48, LEADS-1))
        points.append(data.anchor + 100*total)
    return np.mean(points, axis=0)


def request(loads):
    """Use only the bounded payload. Off-grid delays are interpolation, not extra training."""
    if (not isinstance(loads, pd.Series) or len(loads) != HISTORY
            or not isinstance(loads.index, pd.DatetimeIndex) or loads.index.tz is None
            or loads.index.hasnans or not pd.api.types.is_numeric_dtype(loads)
            or pd.api.types.is_bool_dtype(loads) or pd.api.types.is_complex_dtype(loads)):
        raise ValueError("Expected 1,345 dated half-hourly loads")
    idx = loads.index.tz_convert("UTC")
    issue = idx[-1] + SLOT
    if issue != issue.floor(SLOT) or not idx.equals(
            pd.date_range(issue-HISTORY*SLOT, periods=HISTORY, freq=SLOT)):
        raise ValueError("Misaligned or incomplete half-hour grid")
    raw = loads.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(raw).any() or (raw < 0).any() or np.isnan(raw[-8:]).all():
        raise ValueError("Invalid or stale demand")
    last = np.flatnonzero(np.isfinite(raw))[-1]
    delay = HISTORY-1-last
    if np.isnan(raw[:last]).sum() > 6:
        raise ValueError("More than six internal gaps")
    # V4's batch helper only accepts four benchmark delays. Recreate the same
    # feature ordering here to expose intermediate delays without rounding them.
    z = pd.Series(raw).ffill(limit=LOOKBACK-max(DELAYS)).to_numpy()
    y = z[last]
    target = HISTORY + LEADS
    weekly = target[:, None] - LOOKBACK*np.arange(1, 5)
    if np.isnan(raw[weekly]).all(axis=1).any():
        raise ValueError("No available seasonal reference")
    seasonal = np.nanmedian(raw[weekly], axis=1)
    origin = z[last - LOOKBACK*np.arange(1, 4)]
    ramps = z[weekly[:, :3]] - origin
    anchor = y + ramps.mean(axis=1)
    offset = np.where(LEADS < 48, 48, 96)
    day = z[target-offset] - z[last-offset]
    past = z[last+1-LOOKBACK:last+1]
    clock = calendar(pd.DatetimeIndex([idx[last], *[issue+h*SLOT for h in LEADS]]))
    recent = np.array([(y-1500)/400, delay/7, (y-z[last-1])/70, (y-z[last-6])/300,
                       (y-z[last-48])/200, (y-origin.mean())/150, *clock[0, -2:]])
    known = np.column_stack([
        clock[1:], np.broadcast_to(recent, (len(LEADS), len(recent))), LEADS/48,
        (anchor-y)/300, day/300, (y+day-anchor)/100, (seasonal-anchor)/100,
        (z[weekly[:, 0]]-anchor)/150, ramps.std(axis=1)/100,
    ])
    if not np.isfinite(known).all() or not np.isfinite(past).all():
        raise ValueError("Non-finite network features")
    return Inputs(((past[None]-1500)/400).astype("f4"), known[None].astype("f4"),
                  anchor[None], seasonal[None])


def predict_points(loads):
    """Return lead hours -> predicted MW. Point-only diagnostic, no intervals."""
    data = request(loads)
    forecast = estimates(data, load_weights())[0]
    if not np.isfinite(forecast).all() or (forecast < 0).any():
        raise ValueError("Invalid N-HiTS estimate")
    return {float(h/2): float(value) for h, value in zip(LEADS, forecast, strict=True)}


def certify():
    """Compare all V4 point outputs before publishing a compatibility manifest."""
    from threadpoolctl import threadpool_limits

    from src.models.forward import history
    from src.models.v4_deep_data import inputs

    raw = WEIGHTS.read_bytes()
    weights = _decode(raw)
    recipe = json.loads((PATHS.reports/"v4_deep.json").read_text())
    ref = PATHS.reports/"v4_deep_predictions.csv.gz"
    ref_hash = hashlib.sha256(ref.read_bytes()).hexdigest()
    if recipe["sha256"][ref.name] != ref_hash:
        raise ValueError("V4 reference changed")
    rows = pd.read_csv(ref, parse_dates=["issue_utc"])
    series = history(PATHS.root/"data/snapshots")
    grid = pd.date_range(series.index[0], periods=len(series)+max(LEADS), freq=SLOT)
    clock = calendar(grid)
    differences = []
    with threadpool_limits(1):
        for d in DELAYS:
            panel = rows.loc[rows.missing_slots == d]
            issues, loc = np.unique(series.index.get_indexer(panel.issue_utc), return_inverse=True)
            by_lead = pd.Index(LEADS/2).get_indexer(panel.horizon_hours)
            if (by_lead < 0).any() or (issues < HISTORY).any():
                raise ValueError("Unmatched V4 evaluation key")
            outputs = []
            for start in range(0, len(issues), 512):
                i = issues[start:start+512]
                x = inputs(series.to_numpy(), clock, i, d)
                outputs.append(estimates(x, weights))
                # Check one bounded request in every inference batch.
                sample = series.iloc[i[0]-HISTORY:i[0]].copy()
                if d:
                    sample.iloc[-d:] = np.nan
                bounded = request(sample)
                np.testing.assert_array_equal(x.known[0], bounded.known[0])
                np.testing.assert_array_equal(x.past[0], bounded.past[0])
                np.testing.assert_allclose(outputs[-1][0], estimates(bounded, weights)[0],
                                           rtol=0, atol=MAX_ERROR_MW)
            replay = np.concatenate(outputs, axis=0)[loc, by_lead]
            differences.append(np.abs(replay-panel.nhits_mw.to_numpy()))
    diff = np.concatenate(differences)
    if (len(diff) != 256008 or not np.isfinite(diff).all() or diff.max() > MAX_ERROR_MW):
        raise ValueError(f"Not equivalent to V4: {len(diff)} points, max error {diff.max():.6f} MW")
    meta = dict(format=FORMAT, sha256=hashlib.sha256(raw).hexdigest(),
                reference_sha256=ref_hash, seeds=SEEDS, validation_epochs=[
                    member["best_epoch"] for member in recipe["nhits"]["members"]],
                lookback_slots=LOOKBACK, leads_hours=(LEADS/2).tolist(),
                standardization=dict(past_center=1500, past_scale=400, residual_scale=100),
                validation_end_utc=recipe["validation_end_utc"], fit_end_utc=recipe["fit_end_utc"],
                v4_delays=DELAYS, paired_predictions=len(diff),
                mean_abs_difference_mw=float(diff.mean()), max_abs_difference_mw=float(diff.max()),
                max_tolerance_mw=MAX_ERROR_MW)
    MANIFEST.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--certify", action="store_true", required=True)
    parser.parse_args()
    certify()
