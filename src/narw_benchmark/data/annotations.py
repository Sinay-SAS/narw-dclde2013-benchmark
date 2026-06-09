"""Ground-truth annotation loading from NEFSC/DCLDE CSV files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_ground_truth_from_csv(
    csv_path: Path,
    species: str = "RIWH",
    confidences: tuple[str, ...] = ("Detected",),
) -> tuple[np.ndarray, np.ndarray]:
    """Load GT intervals (start_sec, end_sec) from NEFSC/DCLDE CSV.

    Parameters
    ----------
    csv_path : Path
        Path to the annotation CSV (all-baleen or upcall log).
    species : str
        Species code to filter (default ``RIWH``).
    confidences : tuple of str
        ``Detection_Confidence`` values to include.

    Returns
    -------
    start_sec, end_sec : ndarray
        Epoch-seconds boundaries for each annotation interval.
    """
    csv_path = csv_path.resolve()
    df = pd.read_csv(csv_path)

    if "Species" not in df.columns or "Detection_Confidence" not in df.columns:
        raise ValueError("Annotation CSV: missing Species or Detection_Confidence columns.")
    if "Start_DateTime_ISO8601" not in df.columns or "End_DateTime_ISO8601" not in df.columns:
        raise ValueError(
            "Annotation CSV: missing Start_DateTime_ISO8601 / End_DateTime_ISO8601 columns."
        )

    sp = df["Species"].astype(str).str.strip()
    conf = df["Detection_Confidence"].astype(str).str.strip()
    mask = (sp == species) & (conf.isin(confidences))
    df = df.loc[mask].copy()
    if df.empty:
        raise ValueError(
            f"No annotations for Species={species} and confidences={confidences} "
            f"in {csv_path.name}"
        )

    start = pd.to_datetime(df["Start_DateTime_ISO8601"])
    end = pd.to_datetime(df["End_DateTime_ISO8601"])
    if start.dt.tz is not None:
        start = start.dt.tz_localize(None)
        end = end.dt.tz_localize(None)

    valid = (~start.isna()) & (~end.isna()) & (end > start)
    start = start[valid]
    end = end[valid]
    if start.empty:
        raise ValueError("No valid annotations after start/end filtering.")

    start_sec = start.values.astype("datetime64[ns]").astype("int64") / 1e9
    end_sec = end.values.astype("datetime64[ns]").astype("int64") / 1e9
    return start_sec, end_sec
