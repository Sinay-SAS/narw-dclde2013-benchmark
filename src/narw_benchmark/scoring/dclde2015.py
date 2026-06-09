"""
DCLDE 2015-style scoring in Python.

Reproduces the official DCLDE 2015 Scoring Tools logic (``dclde2015score.m``,
``overlap.m``, ``merge.m`` by M.A. Roch, San Diego State University).

Matching rule
    A detection interval is a *true positive* if it overlaps in time with at
    least one ground-truth interval (inclusive boundaries, matching the Matlab
    ``<=`` / ``>=`` convention).

Metrics
    - Precision = (N_det - FP) / N_det
    - Recall    = (# GT intervals with >= 1 matching detection) / N_gt
    - Coverage  = fraction of a GT (or detection) duration covered by its
      matching counterparts.

References
    DCLDE 2015 Workshop Scoring Tools
    https://www.cetus.ucsd.edu/dclde/
"""

from __future__ import annotations

import numpy as np


def merge_overlapping_intervals(intervals: np.ndarray) -> np.ndarray:
    """Merge overlapping intervals.

    Parameters
    ----------
    intervals : ndarray, shape (N, 2)
        Each row is ``[start, end]``.

    Returns
    -------
    ndarray, shape (M, 2)
        Non-overlapping intervals sorted by start time.
    """
    if intervals is None or len(intervals) == 0:
        return np.array([]).reshape(0, 2)
    arr = np.asarray(intervals, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    arr = np.column_stack([
        np.minimum(arr[:, 0], arr[:, 1]),
        np.maximum(arr[:, 0], arr[:, 1]),
    ])
    arr = arr[np.argsort(arr[:, 0])]
    merged = [arr[0].copy()]
    for i in range(1, len(arr)):
        s, e = arr[i, 0], arr[i, 1]
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return np.array(merged)


def overlap_amount(start: float, stop: float, regions: np.ndarray) -> float:
    """Total time in ``[start, stop]`` covered by *regions*.

    Regions are merged first so that overlapping parts are not double-counted.
    Reproduces ``overlap.m`` from the DCLDE 2015 tools.
    """
    if regions is None or len(regions) == 0:
        return 0.0
    merged = merge_overlapping_intervals(regions)
    covered = 0.0
    for r in range(len(merged)):
        a, b = merged[r, 0], merged[r, 1]
        if b <= start or a >= stop:
            continue
        covered += min(b, stop) - max(a, start)
    return covered


def intervals_overlap(
    a_start: float, a_end: float, b_start: float, b_end: float,
) -> bool:
    """Return ``True`` if ``[a_start, a_end]`` and ``[b_start, b_end]`` overlap.

    Uses inclusive boundaries (``<=``) to match the Matlab convention.
    """
    return a_start <= b_end and b_start <= a_end


def dclde2015_score(
    gt_starts: np.ndarray,
    gt_ends: np.ndarray,
    det_starts: np.ndarray,
    det_ends: np.ndarray,
) -> dict:
    """DCLDE 2015-style overlap-based scoring.

    Parameters
    ----------
    gt_starts, gt_ends : array-like, shape (N,)
        Ground-truth interval boundaries (seconds or any consistent unit).
    det_starts, det_ends : array-like, shape (M,)
        Detection interval boundaries.

    Returns
    -------
    dict
        Keys: ``precision``, ``recall``, ``falsePosI`` (bool array length M),
        ``truthMatches`` (int array length N), ``truthCoverage``,
        ``truthCoveragePct``, ``truthCoverageOverallPct``,
        ``detectionCoverage``, ``detectionCoveragePct``,
        ``detectionCoverageOverallPct``, ``fragmentation``,
        ``associations_gt``, ``associations_det``, ``N_gt``, ``N_det``.
    """
    gt_starts = np.asarray(gt_starts, dtype=float).ravel()
    gt_ends = np.asarray(gt_ends, dtype=float).ravel()
    det_starts = np.asarray(det_starts, dtype=float).ravel()
    det_ends = np.asarray(det_ends, dtype=float).ravel()
    n_gt = len(gt_starts)
    n_det = len(det_starts)
    if n_gt != len(gt_ends) or n_det != len(det_ends):
        raise ValueError("starts and ends length mismatch")

    order_gt = np.argsort(gt_starts)
    gt_s = gt_starts[order_gt]
    gt_e = gt_ends[order_gt]
    gt_durations = gt_e - gt_s

    # Vectorized overlap matrix (N_gt, N_det) — inclusive boundaries (<=)
    ov = (gt_s[:, None] <= det_ends[None, :]) & (
        det_starts[None, :] <= gt_e[:, None]
    )
    false_pos_i = ~np.any(ov, axis=0)
    truth_matches = np.sum(ov, axis=1).astype(int)
    assoc_gt, assoc_det = np.where(ov)

    # Truth coverage
    truth_coverage = np.zeros(n_gt, dtype=float)
    for gidx in range(n_gt):
        jj = np.where(assoc_gt == gidx)[0]
        if len(jj) == 0:
            continue
        det_idx_list = assoc_det[jj]
        regs = np.column_stack([det_starts[det_idx_list], det_ends[det_idx_list]])
        truth_coverage[gidx] = overlap_amount(gt_s[gidx], gt_e[gidx], regs)

    # Detection coverage
    detection_coverage = np.zeros(n_det, dtype=float)
    for didx in range(n_det):
        jj = np.where(assoc_det == didx)[0]
        if len(jj) == 0:
            continue
        gt_idx_list = assoc_gt[jj]
        regs = np.column_stack([gt_s[gt_idx_list], gt_e[gt_idx_list]])
        detection_coverage[didx] = overlap_amount(
            det_starts[didx], det_ends[didx], regs,
        )

    det_durations = det_ends - det_starts
    n_fp = int(false_pos_i.sum())
    precision = (n_det - n_fp) / n_det if n_det > 0 else 1.0
    recall = float((truth_matches > 0).sum()) / n_gt if n_gt > 0 else 1.0

    return {
        "precision": precision,
        "recall": recall,
        "falsePosI": false_pos_i,
        "truthMatches": truth_matches,
        "truthCoverage": truth_coverage,
        "truthCoveragePct": truth_coverage / (gt_durations + 1e-20),
        "truthCoverageOverallPct": (
            truth_coverage.sum() / (gt_durations.sum() + 1e-20) if n_gt else np.nan
        ),
        "detectionCoverage": detection_coverage,
        "detectionCoveragePct": detection_coverage / (det_durations + 1e-20),
        "detectionCoverageOverallPct": (
            detection_coverage.sum() / (det_durations.sum() + 1e-20) if n_det else np.nan
        ),
        "fragmentation": truth_matches,
        "associations_gt": np.array(assoc_gt),
        "associations_det": np.array(assoc_det),
        "N_gt": n_gt,
        "N_det": n_det,
    }


def mark_fp_overlapping_zones(
    det_starts: np.ndarray,
    det_ends: np.ndarray,
    false_pos_i: np.ndarray,
    zone_starts: np.ndarray,
    zone_ends: np.ndarray,
) -> np.ndarray:
    """Force false-positive flags for detections overlapping negative zones.

    Used by the *strict* ``Possibly_Detected`` policy: ambiguous regions count as
    negatives, so any detection overlapping them is penalized even if it also
    matches a confirmed ``Detected`` ground-truth interval.
    """
    out = np.asarray(false_pos_i, dtype=bool).copy()
    if out.size == 0 or zone_starts.size == 0:
        return out
    det_starts = np.asarray(det_starts, dtype=float).ravel()
    det_ends = np.asarray(det_ends, dtype=float).ravel()
    zone_starts = np.asarray(zone_starts, dtype=float).ravel()
    zone_ends = np.asarray(zone_ends, dtype=float).ravel()
    overlap = (zone_starts[:, None] <= det_ends[None, :]) & (
        det_starts[None, :] <= zone_ends[:, None]
    )
    out[np.any(overlap, axis=0)] = True
    return out
