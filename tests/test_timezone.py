import pandas as pd

from src.ingestion.emi import _localize_market_time


def test_emi_fall_back_special_periods_are_distinct_and_regular() -> None:
    source = pd.Series(
        [
            "02/04/2023 01:30:00",
            "02/04/2023 02:00:00",
            "02/04/2023 02:30:00",
            "02/04/2023 02:40:00",
            "02/04/2023 02:50:00",
            "02/04/2023 03:00:00",
        ]
    )
    utc = _localize_market_time(source, "Pacific/Auckland")
    assert utc.is_unique
    assert (utc.diff().dropna() == pd.Timedelta(minutes=30)).all()
    assert utc.iloc[3] == pd.Timestamp("2023-04-01 14:00:00", tz="UTC")


def test_spring_forward_sequence_remains_regular_in_utc() -> None:
    source = pd.Series(["24/09/2023 01:30:00", "24/09/2023 03:00:00"])
    utc = _localize_market_time(source, "Pacific/Auckland")
    assert utc.iloc[1] - utc.iloc[0] == pd.Timedelta(minutes=30)
