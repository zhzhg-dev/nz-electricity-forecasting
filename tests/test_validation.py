import pandas as pd
import pytest

from src.preprocessing.validation import validate_time_series


def test_schema_validation_fails_loudly() -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_time_series(pd.DataFrame({"timestamp_utc": []}), "demand_mw")


def test_validation_reports_duplicates_missing_and_negative_values() -> None:
    frame = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(
                ["2024-01-01T00:00Z", "2024-01-01T00:00Z", "2024-01-01T01:00Z"]
            ),
            "demand_mw": [100.0, -1.0, 120.0],
        }
    )
    report = validate_time_series(frame, "demand_mw")
    assert report["duplicate_timestamps"] == 1
    assert report["missing_expected_periods"] == 1
    assert report["negative_values"] == 1
