"""
Save / load DCLDE evaluation curves for reproducible figure replotting.

Bundle layout (``<stem>.npz`` + ``<stem>_meta.json``):

- ``thresholds``: shared linspace grid (length ``n_thresholds``)
- Per-series arrays: ``{series_id}__prec``, ``__rec``, ``__fp_h``, ``__fpr``, ``__tpr``
- Optional std arrays for aggregated series: ``{series_id}__prec_std``, etc.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

META_VERSION = 1


def _curve_to_arrays(curve: dict[str, Any]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in ("prec", "rec", "fp_h", "fpr", "tpr", "prec_std", "rec_std", "fp_h_std", "fpr_std", "tpr_std"):
        if key in curve and curve[key] is not None:
            arr = np.asarray(curve[key], dtype=float)
            if arr.size:
                out[key] = arr
    return out


def save_curve_bundle(
    stem: Path,
    *,
    meta: dict[str, Any],
    series: dict[str, dict[str, Any]],
    thresholds: np.ndarray | None = None,
) -> tuple[Path, Path]:
    """Write ``<stem>.npz`` and ``<stem>_meta.json``."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    npz_path = stem.with_suffix(".npz")
    meta_path = stem.parent / f"{stem.name}_meta.json"

    payload: dict[str, np.ndarray] = {}
    if thresholds is not None and len(thresholds):
        payload["thresholds"] = np.asarray(thresholds, dtype=float)

    for series_id, curve in series.items():
        for key, arr in _curve_to_arrays(curve).items():
            payload[f"{series_id}__{key}"] = arr

    np.savez_compressed(npz_path, **payload)

    meta_out = {"version": META_VERSION, **meta, "series_ids": list(series.keys())}
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return npz_path, meta_path


def load_curve_bundle(stem: Path) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], np.ndarray | None]:
    """Load meta dict, series curves, and optional thresholds."""
    stem = Path(stem)
    npz_path = stem.with_suffix(".npz")
    meta_path = stem.parent / f"{stem.name}_meta.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = np.load(npz_path)
    thresholds = data["thresholds"] if "thresholds" in data else None

    series: dict[str, dict[str, np.ndarray]] = {}
    for series_id in meta.get("series_ids", []):
        curve: dict[str, np.ndarray] = {}
        prefix = f"{series_id}__"
        for key in data.files:
            if key.startswith(prefix):
                curve[key[len(prefix):]] = data[key]
        if curve:
            series[series_id] = curve

    return meta, series, thresholds
