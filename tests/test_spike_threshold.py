import pandas as pd
import pytest

from src.models.train_spike import fit_spike_threshold


def test_spike_threshold_uses_only_values_passed_as_training_data() -> None:
    training = pd.Series(range(100))
    threshold = fit_spike_threshold(training, 0.975)
    future_with_extreme = pd.concat([training, pd.Series([1_000_000])], ignore_index=True)
    assert threshold == pytest.approx(96.525)
    assert fit_spike_threshold(future_with_extreme, 0.975) != pytest.approx(threshold)


def test_invalid_percentile_is_rejected() -> None:
    with pytest.raises(ValueError):
        fit_spike_threshold(pd.Series([1, 2, 3]), 1.0)
