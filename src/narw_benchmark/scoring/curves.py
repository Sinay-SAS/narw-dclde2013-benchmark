"""
Evaluation curves for bioacoustic detectors.

Implements precision–recall, FP/h vs recall, and segment-level ROC on top of
the DCLDE 2015 scoring backend.

Two post-processing modes are supported:

1. **Fixed-window (default)**: fixed-length 2 s detection windows, optionally
   followed by 1-D NMS.
2. **Variable-length**: moving average on raw scores, then consecutive
   above-threshold frames are grouped into detections with min/max duration
   constraints.

All functions are pure computation — no file I/O, no plotting, no hardcoded
paths.  They operate on numpy arrays and pandas DataFrames with the columns
``date_dt`` (datetime64) and ``call`` (float score).
"""

from __future__ import annotations

import bisect
import sys

import numpy as np
import pandas as pd

from narw_benchmark.scoring.dclde2015 import dclde2015_score, mark_fp_overlapping_zones
from narw_benchmark.utils import datetime64_to_epoch_sec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def segments_to_intervals_sec(
    date_dt_series: pd.Series,
    window_sec: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert segment start datetimes to ``(start_sec, end_sec)`` arrays.

    Parameters
    ----------
    date_dt_series : pd.Series
        Datetime values for each segment start.
    window_sec : float
        Duration of each segment window (default 2 s).

    Returns
    -------
    start_sec, end_sec : ndarray
        Epoch-seconds arrays.
    """
    t_sec = datetime64_to_epoch_sec(date_dt_series.values)
    return t_sec, t_sec + window_sec


def apply_nms_1d(
    df_model: pd.DataFrame,
    window_sec: float = 2.0,
    base_threshold: float = 0.05,
) -> pd.DataFrame:
    """Temporal 1-D non-maximum suppression on sliding windows.

    Keeps the highest-scoring non-overlapping windows.  Only windows with
    ``call >= base_threshold`` are considered.

    Parameters
    ----------
    df_model : DataFrame
        Must contain ``call`` (float) and ``date_dt`` (datetime) columns.
    window_sec : float
        Window duration used for overlap detection.
    base_threshold : float
        Minimum score to be considered by the NMS.

    Returns
    -------
    DataFrame
        Subset of *df_model* after NMS, sorted by time.
    """
    if df_model.empty:
        return df_model.copy()

    df = df_model.copy()
    scores = df["call"].astype(float).values
    mask = scores >= float(base_threshold)
    if not mask.any():
        return df.iloc[0:0].copy()

    df_sel = df.loc[mask].copy()
    n_candidates = len(df_sel)
    print(f"  NMS: {n_candidates} candidates (score >= {base_threshold}) ...")
    t_sec = datetime64_to_epoch_sec(df_sel["date_dt"].values)
    df_sel["_t_sec"] = t_sec

    order = np.argsort(df_sel["call"].values)[::-1]
    t_sorted = t_sec[order]

    keep_flags = np.zeros(n_candidates, dtype=bool)
    kept_starts: list[float] = []  # sorted list of kept interval starts

    log_step = max(1, n_candidates // 20)
    for count, (idx_pos, t0) in enumerate(zip(order, t_sorted)):
        if count % log_step == 0:
            sys.stdout.write(
                f"\r  NMS: {count}/{n_candidates} ({count * 100 // n_candidates}%)"
            )
            sys.stdout.flush()

        s0, e0 = t0, t0 + window_sec
        # Binary search: only check kept intervals whose start is in (s0 - window_sec, e0)
        lo = bisect.bisect_right(kept_starts, s0 - window_sec)
        hi = bisect.bisect_left(kept_starts, e0)
        overlap = False
        for j in range(lo, hi):
            sk = kept_starts[j]
            if sk < e0 and sk + window_sec > s0:
                overlap = True
                break
        if not overlap:
            keep_flags[idx_pos] = True
            ins = bisect.bisect_left(kept_starts, s0)
            kept_starts.insert(ins, s0)

    sys.stdout.write(f"\r  NMS: {n_candidates}/{n_candidates} (100%) -> {keep_flags.sum()} kept\n")
    sys.stdout.flush()

    df_nms = df_sel.loc[keep_flags].drop(columns=["_t_sec"])
    return df_nms.sort_values("date_dt").reset_index(drop=True)


def build_discard_mask_for_segments(
    date_dt_series: pd.Series,
    discard_starts_sec: np.ndarray,
    discard_ends_sec: np.ndarray,
    window_sec: float = 2.0,
) -> np.ndarray:
    """Boolean mask: ``True`` for segments overlapping any discard zone.

    A segment ``[s, s+window_sec]`` is discarded when it overlaps any
    ``[ds, de]`` interval in the discard list.

    Parameters
    ----------
    date_dt_series : pd.Series
        Datetime values for each segment start.
    discard_starts_sec, discard_ends_sec : ndarray
        Epoch-seconds boundaries of zones to discard.
    window_sec : float
        Segment window duration.

    Returns
    -------
    ndarray of bool
    """
    n_seg = len(date_dt_series)
    mask = np.zeros(n_seg, dtype=bool)
    if n_seg == 0 or discard_starts_sec.size == 0:
        return mask

    seg_starts_sec, _ = segments_to_intervals_sec(date_dt_series, window_sec)

    order = np.argsort(discard_starts_sec)
    ds = discard_starts_sec[order]
    de = discard_ends_sec[order]
    merged_s: list[float] = []
    merged_e: list[float] = []
    cur_s, cur_e = ds[0], de[0]
    for s, e in zip(ds[1:], de[1:]):
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            merged_s.append(cur_s)
            merged_e.append(cur_e)
            cur_s, cur_e = s, e
    merged_s.append(cur_s)
    merged_e.append(cur_e)

    merged_s_arr = np.asarray(merged_s, dtype=float)
    merged_e_arr = np.asarray(merged_e, dtype=float)

    for a, b in zip(merged_s_arr, merged_e_arr):
        lo = np.searchsorted(seg_starts_sec, a - window_sec, side="right")
        hi = np.searchsorted(seg_starts_sec, b, side="left")
        if hi > lo:
            mask[lo:hi] = True

    return mask


def intervals_overlap_zones(
    starts_sec: np.ndarray,
    ends_sec: np.ndarray,
    zone_starts_sec: np.ndarray,
    zone_ends_sec: np.ndarray,
) -> np.ndarray:
    """Return a boolean mask: True where each interval overlaps any negative zone."""
    n = len(starts_sec)
    if n == 0 or zone_starts_sec.size == 0:
        return np.zeros(n, dtype=bool)
    overlap = (zone_starts_sec[:, None] <= ends_sec[None, :]) & (
        starts_sec[None, :] <= zone_ends_sec[:, None]
    )
    return np.any(overlap, axis=0)


def _precision_from_fp_flags(n_det: int, false_pos_i: np.ndarray) -> float:
    n_fp = int(false_pos_i.sum())
    return (n_det - n_fp) / n_det if n_det > 0 else 1.0


# ---------------------------------------------------------------------------
# Variable-length post-processing (moving average + grouped detections)
# ---------------------------------------------------------------------------

def apply_moving_average(scores: np.ndarray, window: int) -> np.ndarray:
    """Smooth *scores* with a centered moving average.

    Uses ``np.convolve(scores, ones(window), 'same') / window``, which pads
    symmetrically at the edges.

    Parameters
    ----------
    scores : ndarray
        Raw probability scores, assumed sorted by time.
    window : int
        Number of frames for the averaging kernel.  ``window=1`` is a no-op.

    Returns
    -------
    ndarray
        Smoothed scores, same length as *scores*.
    """
    if window <= 1 or len(scores) == 0:
        return scores.copy()
    return np.convolve(scores, np.ones(window), "same") / window


def form_variable_length_detections(
    times_sec: np.ndarray,
    smoothed_scores: np.ndarray,
    threshold: float,
    min_frames: int = 1,
    max_frames: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Group consecutive above-threshold frames into variable-length detections.

    Parameters
    ----------
    times_sec : ndarray
        Epoch-seconds of each frame, **must be sorted** ascending.
    smoothed_scores : ndarray
        Scores (typically after moving average), same length as *times_sec*.
    threshold : float
        Frames with ``smoothed_scores > threshold`` are considered positive.
    min_frames : int
        Minimum number of consecutive positive frames to accept as a
        detection (strict ``>``: ``len(buf) > min_frames``).
    max_frames : int
        Maximum number of consecutive positive frames (strict ``<``).

    Returns
    -------
    det_starts, det_ends : ndarray
        Start and end times (epoch-seconds) of each formed detection.
        Empty arrays if nothing passes the filters.
    """
    above = smoothed_scores > threshold

    det_s: list[float] = []
    det_e: list[float] = []
    buf_start = -1
    buf_len = 0

    for i, flag in enumerate(above):
        if flag:
            if buf_len == 0:
                buf_start = i
            buf_len += 1
        else:
            if buf_len > min_frames and buf_len < max_frames:
                det_s.append(times_sec[buf_start])
                det_e.append(times_sec[buf_start + buf_len - 1])
            buf_len = 0

    if buf_len > min_frames and buf_len < max_frames:
        det_s.append(times_sec[buf_start])
        det_e.append(times_sec[buf_start + buf_len - 1])

    return np.asarray(det_s, dtype=float), np.asarray(det_e, dtype=float)


def compute_variable_length_curves(
    gt_starts_sec: np.ndarray,
    gt_ends_sec: np.ndarray,
    times_sec: np.ndarray,
    smoothed_scores: np.ndarray,
    total_hours: float,
    n_thresholds: int = 200,
    min_frames: int = 1,
    max_frames: int = 200,
    negative_starts_sec: np.ndarray | None = None,
    negative_ends_sec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and FP/h curves using variable-length detections.

    Parameters
    ----------
    gt_starts_sec, gt_ends_sec : ndarray
        Ground-truth interval boundaries in epoch-seconds.
    times_sec : ndarray
        Epoch-seconds of each frame (sorted ascending).
    smoothed_scores : ndarray
        Scores after moving average, same length as *times_sec*.
    total_hours : float
        Total duration covered by the data (hours).
    n_thresholds : int
        Number of score thresholds to sweep.
    min_frames, max_frames : int
        Duration constraints for ``form_variable_length_detections``.
    negative_starts_sec, negative_ends_sec : ndarray, optional
        Ambiguous/negative zones for the strict ``Possibly_Detected`` policy.

    Returns
    -------
    precisions, recalls, fp_per_hour : ndarray
        Arrays of length *n_thresholds*.
    """
    if gt_starts_sec.size == 0:
        return np.array([]), np.array([]), np.array([])

    neg_s = negative_starts_sec if negative_starts_sec is not None else np.array([])
    neg_e = negative_ends_sec if negative_ends_sec is not None else np.array([])

    thr_values = np.linspace(0.0, 1.0, n_thresholds)
    precisions: list[float] = []
    recalls: list[float] = []
    fp_per_hour: list[float] = []

    for i, t in enumerate(thr_values):
        if n_thresholds > 10:
            pct = (i + 1) * 100 // n_thresholds
            sys.stdout.write(f"\r  thresholds: {i + 1}/{n_thresholds} ({pct}%)")
            sys.stdout.flush()

        det_s, det_e = form_variable_length_detections(
            times_sec, smoothed_scores, t, min_frames, max_frames,
        )
        if det_s.size == 0:
            precisions.append(1.0)
            recalls.append(0.0)
            fp_per_hour.append(0.0)
            continue

        res = dclde2015_score(gt_starts_sec, gt_ends_sec, det_s, det_e)
        false_pos_i = res["falsePosI"]
        if neg_s.size > 0:
            false_pos_i = mark_fp_overlapping_zones(det_s, det_e, false_pos_i, neg_s, neg_e)
        precisions.append(_precision_from_fp_flags(res["N_det"], false_pos_i))
        recalls.append(res["recall"])
        n_fp = int(false_pos_i.sum())
        fp_per_hour.append(n_fp / total_hours if total_hours > 0 else 0.0)

    if n_thresholds > 10:
        sys.stdout.write("\n")
        sys.stdout.flush()

    return np.array(precisions), np.array(recalls), np.array(fp_per_hour)


# ---------------------------------------------------------------------------
# Curve computation (fixed-window)
# ---------------------------------------------------------------------------

def compute_fixed_window_curves(
    gt_starts_sec: np.ndarray,
    gt_ends_sec: np.ndarray,
    df_model: pd.DataFrame,
    total_hours: float,
    n_thresholds: int = 200,
    window_sec: float = 2.0,
    negative_starts_sec: np.ndarray | None = None,
    negative_ends_sec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and FP/h curves (fixed 2 s windows, DCLDE 2015 scoring).

    Parameters
    ----------
    gt_starts_sec, gt_ends_sec : ndarray
        Ground-truth interval boundaries in epoch-seconds.
    df_model : DataFrame
        Inference results with ``date_dt`` and ``call`` columns.
    total_hours : float
        Total duration covered by the data (hours).
    n_thresholds : int
        Number of score thresholds to sweep.
    window_sec : float
        Detection window duration.
    negative_starts_sec, negative_ends_sec : ndarray, optional
        Ambiguous/negative zones (``Possibly_Detected`` under the strict policy).
        Detections overlapping these intervals are forced to false positives.

    Returns
    -------
    precisions, recalls, fp_per_hour : ndarray
        Arrays of length *n_thresholds*.
    """
    if gt_starts_sec.size == 0:
        return np.array([]), np.array([]), np.array([])

    neg_s = negative_starts_sec if negative_starts_sec is not None else np.array([])
    neg_e = negative_ends_sec if negative_ends_sec is not None else np.array([])

    thr_values = np.linspace(0.0, 1.0, n_thresholds)
    precisions: list[float] = []
    recalls: list[float] = []
    fp_per_hour: list[float] = []

    scores = df_model["call"].astype(float).values

    for i, t in enumerate(thr_values):
        if n_thresholds > 10:
            pct = (i + 1) * 100 // n_thresholds
            sys.stdout.write(f"\r  thresholds: {i + 1}/{n_thresholds} ({pct}%)")
            sys.stdout.flush()
        sel = df_model[scores >= t]
        if sel.empty:
            precisions.append(1.0)
            recalls.append(0.0)
            fp_per_hour.append(0.0)
            continue
        det_s, det_e = segments_to_intervals_sec(sel["date_dt"], window_sec)
        res = dclde2015_score(gt_starts_sec, gt_ends_sec, det_s, det_e)
        false_pos_i = res["falsePosI"]
        if neg_s.size > 0:
            false_pos_i = mark_fp_overlapping_zones(det_s, det_e, false_pos_i, neg_s, neg_e)
        precisions.append(_precision_from_fp_flags(res["N_det"], false_pos_i))
        recalls.append(res["recall"])
        n_fp = int(false_pos_i.sum())
        fp_per_hour.append(n_fp / total_hours if total_hours > 0 else 0.0)

    if n_thresholds > 10:
        sys.stdout.write("\n")
        sys.stdout.flush()

    return np.array(precisions), np.array(recalls), np.array(fp_per_hour)


def make_segment_labels_from_gt(
    gt_starts_sec: np.ndarray,
    gt_ends_sec: np.ndarray,
    seg_start_sec: np.ndarray,
    window_sec: float = 2.0,
) -> np.ndarray:
    """Build per-segment binary labels from GT intervals.

    A segment ``[s, s+window_sec]`` is **positive** when it *entirely contains*
    at least one GT annotation ``[gs, ge]``, i.e. ``gs >= s`` and
    ``ge <= s + window_sec``.

    Parameters
    ----------
    gt_starts_sec, gt_ends_sec : ndarray
        Ground-truth interval boundaries.
    seg_start_sec : ndarray
        Start time of each segment.
    window_sec : float
        Segment window duration.

    Returns
    -------
    ndarray of bool
    """
    n_seg = len(seg_start_sec)
    if n_seg == 0 or gt_starts_sec.size == 0:
        return np.zeros(n_seg, dtype=bool)

    order = np.argsort(seg_start_sec)
    seg_sorted = seg_start_sec[order]
    labels_sorted = np.zeros(n_seg, dtype=bool)

    for gs, ge in zip(gt_starts_sec, gt_ends_sec):
        lo = np.searchsorted(seg_sorted, ge - window_sec, side="left")
        hi = np.searchsorted(seg_sorted, gs, side="right")
        if hi > lo:
            labels_sorted[lo:hi] = True

    labels = np.zeros(n_seg, dtype=bool)
    labels[order] = labels_sorted
    return labels


def compute_segment_roc_from_gt(
    gt_starts_sec: np.ndarray,
    gt_ends_sec: np.ndarray,
    df_model: pd.DataFrame,
    n_thresholds: int = 200,
    window_sec: float = 2.0,
    balance_pos_neg: bool = True,
    random_seed: int = 42,
    negative_starts_sec: np.ndarray | None = None,
    negative_ends_sec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment-level ROC curve (TPR vs FPR) from GT intervals.

    Parameters
    ----------
    gt_starts_sec, gt_ends_sec : ndarray
        Ground-truth interval boundaries.
    df_model : DataFrame
        Inference results with ``date_dt`` and ``call`` columns.
    n_thresholds : int
        Number of score thresholds to sweep.
    window_sec : float
        Segment window duration.
    balance_pos_neg : bool
        If ``True``, subsample the majority class to equalise counts.
    random_seed : int
        Seed for the balancing RNG.
    negative_starts_sec, negative_ends_sec : ndarray, optional
        Ambiguous/negative zones for the strict ``Possibly_Detected`` policy.

    Returns
    -------
    fprs, tprs : ndarray
        Arrays of length *n_thresholds*.
    """
    if df_model.empty or gt_starts_sec.size == 0:
        return np.array([]), np.array([])

    neg_s = negative_starts_sec if negative_starts_sec is not None else np.array([])
    neg_e = negative_ends_sec if negative_ends_sec is not None else np.array([])

    seg_starts_sec, seg_ends_sec = segments_to_intervals_sec(df_model["date_dt"], window_sec)
    y_true_all = make_segment_labels_from_gt(
        gt_starts_sec, gt_ends_sec, seg_starts_sec, window_sec,
    )
    if neg_s.size > 0:
        ambiguous = intervals_overlap_zones(seg_starts_sec, seg_ends_sec, neg_s, neg_e)
        y_true_all = y_true_all & ~ambiguous
    y_score_all = df_model["call"].astype(float).values

    pos_idx = np.where(y_true_all)[0]
    neg_idx = np.where(~y_true_all)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    if n_pos == 0 or n_neg == 0:
        return np.array([]), np.array([])

    if balance_pos_neg:
        n_keep = min(n_pos, n_neg)
        rng = np.random.default_rng(random_seed)
        keep_pos = (
            rng.choice(pos_idx, size=n_keep, replace=False)
            if n_pos > n_keep else pos_idx
        )
        keep_neg = (
            rng.choice(neg_idx, size=n_keep, replace=False)
            if n_neg > n_keep else neg_idx
        )
        keep = np.sort(np.concatenate([keep_pos, keep_neg]))
        y_true = y_true_all[keep]
        y_score = y_score_all[keep]
    else:
        y_true = y_true_all
        y_score = y_score_all

    thr_values = np.linspace(0.0, 1.0, n_thresholds)
    fprs: list[float] = []
    tprs: list[float] = []
    for t in thr_values:
        y_pred = y_score >= t
        tp = np.logical_and(y_pred, y_true).sum()
        fp = np.logical_and(y_pred, ~y_true).sum()
        fn = np.logical_and(~y_pred, y_true).sum()
        tn = np.logical_and(~y_pred, ~y_true).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tprs.append(tpr)
        fprs.append(fpr)
    return np.array(fprs), np.array(tprs)
