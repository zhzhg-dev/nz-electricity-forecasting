"""Offline Auckland sunrise/sunset features; no measured irradiance or weather.

NOAA GML, General Solar Position Calculations, pp. 1–2:
https://www.gml.noaa.gov/grad/solcalc/solareqns.PDF
V1 fixes fractional year at noon on the NZ calendar date, including leap years.
"""
import numpy as np
import pandas as pd

from src.models.demand_v2 import SLOT, ZONE

VERSION = "noaa-gml-noon-v1"
LATITUDE, LONGITUDE = -36.85, 174.76


def features(targets: pd.DatetimeIndex) -> pd.DataFrame:
    """Signed elapsed minutes at target start; daylight spans [sunrise, sunset)."""
    if (not isinstance(targets, pd.DatetimeIndex) or str(targets.tz) != "UTC"
            or targets.hasnans or not targets.equals(targets.floor(SLOT))):
        raise ValueError("Expected UTC half-hour target starts")
    dates = targets.tz_convert(ZONE).tz_localize(None).normalize()
    gamma = (2*np.pi*(dates.dayofyear.to_numpy()-1)
             / np.where(dates.is_leap_year, 366., 365.))
    eq = 229.18*(.000075 + .001868*np.cos(gamma) - .032077*np.sin(gamma)
                 - .014615*np.cos(2*gamma) - .040849*np.sin(2*gamma))
    decl = (.006918 - .399912*np.cos(gamma) + .070257*np.sin(gamma)
            - .006758*np.cos(2*gamma) + .000907*np.sin(2*gamma)
            - .002697*np.cos(3*gamma) + .001480*np.sin(3*gamma))
    lat = np.radians(LATITUDE)
    hour_cos = ((np.cos(np.radians(90.833)) - np.sin(lat)*np.sin(decl))
                / (np.cos(lat)*np.cos(decl)))
    half_day = 4*np.degrees(np.arccos(hour_cos))
    noon = 720 - 4*LONGITUDE - eq
    # NOAA times use UTC minutes relative to the nominal calendar date. Auckland
    # sunrise is on the previous UTC date: keep negative minutes, never wrap.
    minute = (targets - dates.tz_localize("UTC")).total_seconds().to_numpy()/60
    since, until = minute-(noon-half_day), noon+half_day-minute
    return pd.DataFrame({
        "since_sunrise_min": since,
        "until_sunset_min": until,
        "daylight_min": 2*half_day,
        "is_daylight": ((since >= 0) & (until > 0)).astype(np.int8),
    }, index=targets)
