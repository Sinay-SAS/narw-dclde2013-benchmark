"""Shared utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def timestamp_to_epoch_sec(ts: pd.Timestamp) -> float:
    """Convert a pandas Timestamp to epoch seconds."""
    return float(pd.Timestamp(ts).timestamp())


def datetime64_to_epoch_sec(arr: np.ndarray) -> np.ndarray:
    """Convert a datetime64 array (any unit) to epoch seconds."""
    dt_ns = arr.astype("datetime64[ns]")
    return dt_ns.astype(np.int64) / 1e9


def datetime_series_to_epoch_sec(series: pd.Series) -> np.ndarray:
    """Convert a datetime Series to epoch seconds."""
    return datetime64_to_epoch_sec(series.values.astype("datetime64[ns]"))
