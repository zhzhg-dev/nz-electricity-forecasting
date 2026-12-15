"""Matched issue-time stress tests. Never invent V4 forecasts for 8–12 slots."""
import numpy as np
import pandas as pd

from src.config import PATHS
from src.models.demand_v2 import SLOT, ZONE
from src.models.forward import history, block_bounds
from src.v5.profile import LEVELS, FIELDS, PEAK, distribution, matrix, load

OUT = PATHS.reports
KEY = ["issue_utc", "horizon_hours", "delay_slots"]


def score(f):
    y = f.actual_mw.to_numpy()
    high = y >= PEAK
    err = f.p50.to_numpy()-y
    covered = (y >= f.p05) & (y <= f.p95)
    gap = y[:, None] - f[list(FIELDS)].to_numpy()
    row = dict(n=len(y), high_n=int(high.sum()), mae_mw=np.abs(err).mean(), bias_mw=err.mean(),
               high_mae_mw=np.abs(err[high]).mean() if high.any() else None,
               high_bias_mw=err[high].mean() if high.any() else None,
               coverage=covered.mean(), high_coverage=covered[high].mean(),
               width_mw=(f.p95-f.p05).mean(), brier=((f.risk-high)**2).mean(),
               wis_mw=2*np.maximum(LEVELS*gap, (LEVELS-1)*gap).mean())
    for ref in ("seasonal", "nhits", "cat"):
        if ref not in f:
            continue
        loss = np.abs(f[ref].to_numpy()-y)
        delta = np.abs(err)-loss
        row[ref+"_mae"] = loss.mean()
        row[ref+"_lo"], row[ref+"_hi"] = block_bounds(f.target_start_utc, delta)
    return row


def compute(model, s, issues, h, d):
    i = s.index.get_indexer(issues)
    x, anchor = matrix(s, i, h, d)
    q, risk = distribution(model, x, anchor)
    frame = pd.DataFrame(q, columns=FIELDS)
    frame["issue_utc"], frame["target_start_utc"] = issues, s.index[i+h]
    frame["actual_mw"] = s.to_numpy()[i+h]
    frame["horizon_hours"], frame["delay_slots"] = h/2, d
    frame["seasonal"], frame["risk"] = x[:,4], risk
    return frame


def run():
    s = history(PATHS.root/"data/snapshots")
    version, model = load()
    from src.v4.compare import matched
    ref = matched()
    metrics = []
    ledger = []
    for h in (1, 2, 12, 48):
        lead = ref[ref.horizon_hours == h/2]
        times = pd.DatetimeIndex(lead.loc[lead.delay_slots == 5, "issue_utc"])
        for d in (1, 5, 7, 9, 12):
            f = compute(model, s, times, h, d)
            if d <= 7:
                other = lead[lead.delay_slots == d]
                np.testing.assert_array_equal(other.issue_utc, f.issue_utc)
                np.testing.assert_allclose(f.actual_mw, other.actual_mw)
                np.testing.assert_allclose(f.seasonal, other.policy_mw, atol=1e-5)
                f["nhits"] = other.nhits_mw.to_numpy()
                f["cat"] = other.p50.to_numpy()
            winter = f.target_start_utc.dt.tz_convert(ZONE).dt.month.isin([6,7,8])
            for window, batch in (("Jan–Nov", f), ("Winter", f[winter])):
                metrics.append(dict(version=version, window=window, lead=h/2, tail=d, **score(batch)))
            if h == 12 and d == 5:
                ledger.append(f)
    result = pd.DataFrame(metrics)
    result.to_csv(OUT/"v5_profile.csv", index=False, float_format="%.9g")
    ledger[0].to_csv(OUT/"v5_primary.csv.gz", index=False, float_format="%.8f",
                     lineterminator="\n", compression={"method":"gzip","mtime":0})
    print(result.loc[result.lead == 6].drop(columns="version").round(3).to_string(index=False))


if __name__ == "__main__":
    run()
