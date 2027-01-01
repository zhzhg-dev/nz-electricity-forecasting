"""A short float32 decimal must recover its original binary value on verification."""
import numpy as np
import pandas as pd
import pytest

from src.v8 import rstudy


def test_ledger_reads_float32_at_original_precision(tmp_path):
    t = pd.date_range("2025-07-01", periods=2, freq="30min", tz="UTC", name="issue_utc")
    data = pd.DataFrame(dict(target_utc=t+pd.Timedelta(hours=6),
                             actual_mw=[1580., 1900.], previous_mw=[1560., 1580.],
                             ramp=np.array([1593.3333740234375, 1600.], dtype=np.float32)), index=t)
    for model in rstudy.rmetrics.MODELS:
        data[model] = [.03, .42]
    folder = tmp_path/"ledger"
    rstudy.export(folder, {}, data, {}, ledger=True)
    rstudy.verify(folder, {}, data, {}, ledger=True)
    data.iloc[0, data.columns.get_loc("ramp")] = np.nextafter(data.ramp.iloc[0], np.float32(0.))
    with pytest.raises(AssertionError):
        rstudy.verify(folder, {}, data, {}, ledger=True)
