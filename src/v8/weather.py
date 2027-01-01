"""Offline feasibility check for Q-family temperatures. No requests or model fits."""
import numpy as np
import pandas as pd

from src.models.annual_weather import SITES, load_archive
from src.models.demand_v2 import SLOT, ZONE
from src.models.forward import history
from src.v5.weather import SNAPSHOTS
from src.v7 import years
from src.v8.experiment import LEAD, calendar


def match(archive, issues, lag):
    """Return scheduled 00 UTC runs and forecasts as of issue minus five minutes.

    lag is an availability scenario, not proof of historical receipt. Each analog
    uses a shifted initialization AND valid hour. Only needed cells are required.
    """
    if (lag not in (8, 12) or not isinstance(issues, pd.DatetimeIndex)
            or str(issues.tz) != "UTC" or issues.empty or issues.hasnans
            or not issues.is_monotonic_increasing or not issues.is_unique
            or not issues.equals(issues.floor(SLOT))):
        raise ValueError("expected ordered UTC half-hours and an 8 or 12 hour lag")
    for col, freq in [("init_utc", "D"), ("valid_utc", "h")]:
        times = pd.DatetimeIndex(archive[col])
        if str(times.tz) != "UTC" or times.hasnans or not times.equals(times.floor(freq)):
            raise ValueError(f"invalid archive timestamps: {col}")
    if ((archive.valid_utc < archive.init_utc).any() or not archive.site.isin(SITES).all()
            or archive.duplicated(["init_utc", "valid_utc", "site"]).any()):
        raise ValueError("unexpected site, lead or duplicate weather key")
    temps = archive.pivot(index=["init_utc", "valid_utc"], columns="site",
                          values="temperature_c").reindex(columns=["Auckland", "Whangarei"])
    init = (issues - years.MARGIN - pd.Timedelta(hours=lag)).floor("D")
    valid = (issues + LEAD*SLOT).floor("h")

    def pair(hours=0, days=0):
        shift = pd.Timedelta(days=days)
        key = pd.MultiIndex.from_arrays([init-shift, valid-shift-pd.Timedelta(hours=hours)])
        return temps.reindex(key).to_numpy(dtype=float, na_value=np.nan)

    def heat(t):
        return np.maximum(18.-t, 0.)

    target = pair()
    recent = np.stack([heat(pair(hours=h)) for h in range(6)]).mean(axis=2).sum(axis=0)
    x = pd.DataFrame({
        "auckland_c": target[:, 0], "whangarei_c": target[:, 1],
        "site_spread": target[:, 0]-target[:, 1], "heating_degree_hours": recent,
        "cold_tail": np.maximum(12.-target, 0.).mean(axis=1)**2,
        "cooling": np.maximum(target-22., 0.).mean(axis=1),
    }, index=issues)
    for d in (1, 7):
        x[f"heat_diff_{d}d"] = (heat(target)-heat(pair(days=d))).mean(axis=1)
    x.loc[~np.isfinite(x.to_numpy()).all(axis=1), :] = np.nan
    return init, x


def coverage():
    """Count weather-ready rows on the frozen D panel; not a performance estimate."""
    archive, demand = load_archive(), history(SNAPSHOTS)
    rows = []
    for year in years.YEARS:
        grid = calendar(demand, year)
        direct = grid.route.eq("direct") & grid.actual_mw.notna()
        issues = grid.index[direct]
        nz = pd.DatetimeIndex(grid.loc[direct, "target_utc"]).tz_convert(ZONE)
        for lag in (8, 12):
            _, x = match(archive, issues, lag)
            ready = x.notna().all(axis=1).to_numpy()
            for label, mask in [("all", np.ones(len(x), bool)), ("winter", nz.month.isin([6, 7, 8]))]:
                rows.append(dict(year=year, lag_hours=lag, period=label, eligible=mask.sum(),
                                 ready=ready[mask].sum(), fraction=ready[mask].mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(coverage().to_csv(index=False, float_format="%.8f"), end="")
