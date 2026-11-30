import pandas as pd
import pytest

from src.models.weather_study import SITES, match_vintages, parse_run


def test_revision_requires_both_sites_available_before_issue():
    init = pd.Timestamp("2025-10-01T00:00Z")
    issue = init + pd.Timedelta(hours=12)
    target = issue + pd.Timedelta(hours=6)
    rows = []
    for age, temp, delays in [(0, 5., [8, 8]), (6, 10., [5, 7])]:
        run = init + pd.Timedelta(hours=age)
        for site, delay in zip(SITES, delays):
            rows.append({"site": site, "init_utc": run, "valid_utc": target,
                         "available_utc": run + pd.Timedelta(hours=delay), "temperature_c": temp})
    archive = pd.DataFrame(rows)
    matched = match_vintages(archive, pd.DatetimeIndex([issue]), 12)
    assert matched.iloc[0].Auckland == 5  # Newer run's second site only arrives at 13:00.
    archive.loc[3, "available_utc"] = issue
    assert match_vintages(archive, pd.DatetimeIndex([issue]), 12).iloc[0].Auckland == 10


def test_no_forward_fill_across_missing_forecast_hours():
    issue = pd.Timestamp("2025-10-04T12:30Z")
    valid = (issue + pd.Timedelta(hours=6)).floor("h")
    data = pd.DataFrame([
        {"site": site, "valid_utc": valid, "init_utc": issue.floor("D"),
         "available_utc": issue.floor("h"), "temperature_c": 15.} for site in SITES
    ])
    issues = pd.DatetimeIndex([issue, issue + pd.Timedelta(hours=1)])
    out = match_vintages(data, issues, 12)
    assert out.iloc[0].Auckland == 15
    assert pd.isna(out.iloc[1].Auckland)
    with pytest.raises(ValueError, match="Duplicate"):
        match_vintages(pd.concat([data, data.iloc[[0]]]), issues, 12)


def test_provider_payload_carries_explicit_availability_assumption():
    init = pd.Timestamp("2025-10-01T00:00Z")
    point = {"utc_offset_seconds": 0, "hourly_units": {"temperature_2m": "°C"},
             "hourly": {"time": ["2025-10-01T00:00"], "temperature_2m": [15.2]}}
    payload = [dict(point, latitude=lat, longitude=lon) for lat, lon in SITES.values()]
    data = parse_run(payload, init, 8)
    assert set(data.site) == set(SITES)
    assert (data.available_utc == init + pd.Timedelta(hours=8)).all()
    assert data.availability_basis.unique().tolist() == ["assumed_init_plus_8h"]
    with pytest.raises(ValueError, match="valid-time grid"):
        parse_run(payload, init + pd.Timedelta(days=1), 8)
    with pytest.raises(ValueError, match="location mismatch"):
        parse_run(payload[::-1], init, 8)
