"""Explicit one-to-one cross-study joins. Never rank differently sized samples."""
import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import ZONE
from src.models.forward import block_bounds
from src.v4.model import FIELDS

OUT = PATHS.reports
KEY = ["issue_utc", "horizon_hours", "delay_slots"]
POINTS = ["policy_mw", "tree_mw", "ramp", "p50", "fixed", "gate", "nhits_mw", "patchtst_mw"]


def matched():
    base = pd.read_csv(OUT/"v4_predictions.csv.gz", parse_dates=["issue_utc", "target_start_utc"])
    base = base.loc[base.delay_slots.isin([0, 1, 5, 7])]
    for file in ("deep", "tree"):
        comparison = pd.read_csv(OUT/f"v4_{file}_predictions.csv.gz", parse_dates=["issue_utc"])
        comparison = comparison.rename(columns={"missing_slots":"delay_slots"})
        base = base.merge(comparison, on=KEY, how="outer", validate="1:1")
    if base.isna().any().any():
        raise ValueError("Unequal keys or invalid predictions")
    np.testing.assert_allclose(base.v3_mw, base.policy_mw, atol=2e-6, rtol=0)
    return base.sort_values(KEY)


def summary(base):
    winter = base.target_start_utc.dt.tz_convert(ZONE).dt.month.isin([6, 7, 8])
    for period, data in [("Jan–Nov 2026", base), ("Winter 2026", base[winter]),
                         *base.groupby("split")]:
        for (h, d), part in data.groupby(KEY[1:]):
            err = part[POINTS].sub(part.actual_mw, axis=0).abs()
            row = dict(period=period, horizon_hours=h, delay_slots=d, n=len(err), **err.mean())
            for name in ("nhits_mw", "gate", "tree_mw"):
                delta = err[name] - err.p50
                row[name+"_minus_cat"] = delta.mean()
                row[name+"_lo"], row[name+"_hi"] = block_bounds(part.target_start_utc, delta)
            yield row


def sample_summary(base):
    from src.models.v4_chronos import OUTPUTS
    from src.models.v4_chronos_score import validated, wis
    forecasts = validated()
    for (variant, days, h, d), f in forecasts.groupby(["variant", "context_days", *KEY[1:]]):
        data = f[KEY+OUTPUTS].merge(base, on=KEY, validate="1:1", suffixes=("_zs",""))
        if len(data) != len(f) or len(data) != 176:
            raise ValueError("Incomplete sample")
        err = data[POINTS+["chronos_mw"]].sub(data.actual_mw, axis=0).abs()
        delta = err.chronos_mw - err.p50
        lo, hi = block_bounds(data.target_start_utc, delta)
        cat = data[list(FIELDS)].to_numpy()
        zs = data[[k+"_zs" if k in FIELDS else k for k in OUTPUTS]].to_numpy()
        y = data.actual_mw.to_numpy()
        yield dict(variant=variant, days=days, horizon_hours=h, delay_slots=d, n=len(data),
                   **err.mean(), delta_vs_cat=delta.mean(), lo=lo, hi=hi,
                   cat_wis=wis(y, cat), chronos_wis=wis(y,zs))


def run():
    base = matched()
    for name, rows in (("matched", summary(base)), ("sample", sample_summary(base))):
        data = pd.DataFrame(rows)
        data.to_csv(OUT/f"v4_{name}.csv", index=False, float_format="%.8f")
        print(data[(data.horizon_hours == 6) & (data.delay_slots == 5)].to_string(index=False))


if __name__ == "__main__":
    run()
