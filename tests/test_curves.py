"""Tests for fixed-window and variable-length curve computation."""

import numpy as np
import pandas as pd
import pytest

from narw_benchmark.scoring.curves import (
    apply_moving_average,
    apply_nms_1d,
    compute_fixed_window_curves,
    form_variable_length_detections,
    make_segment_labels_from_gt,
    segments_to_intervals_sec,
)


def _make_df(n: int = 20, base_score: float = 0.5) -> pd.DataFrame:
    dates = pd.date_range("2009-04-01", periods=n, freq="500ms")
    return pd.DataFrame({
        "date_dt": dates,
        "call": np.full(n, base_score),
    })


def test_segments_to_intervals_sec():
    dates = pd.Series(pd.date_range("2009-04-01", periods=3, freq="2s"))
    s, e = segments_to_intervals_sec(dates, window_sec=2.0)
    assert len(s) == 3
    assert np.allclose(e - s, 2.0)


def test_apply_moving_average_noop():
    scores = np.array([0.1, 0.5, 0.9])
    out = apply_moving_average(scores, window=1)
    np.testing.assert_allclose(out, scores)


def test_apply_moving_average_smooths():
    scores = np.array([0.0, 1.0, 0.0])
    out = apply_moving_average(scores, window=3)
    assert out[1] == pytest.approx(1.0 / 3.0, abs=0.01)


def test_form_variable_length_detections():
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    scores = np.array([0.1, 0.9, 0.9, 0.1, 0.1])
    det_s, det_e = form_variable_length_detections(
        times, scores, threshold=0.5, min_frames=1, max_frames=10,
    )
    assert len(det_s) >= 1


def test_nms_keeps_highest():
    df = pd.DataFrame({
        "date_dt": pd.date_range("2009-04-01", periods=5, freq="1s"),
        "call": [0.1, 0.9, 0.3, 0.8, 0.2],
    })
    out = apply_nms_1d(df, window_sec=2.0, base_threshold=0.05)
    assert len(out) < len(df)
    assert out["call"].max() >= 0.8


def test_make_segment_labels_from_gt():
    gt_s = np.array([1.0])
    gt_e = np.array([1.5])
    seg_s = np.array([0.0, 1.0, 2.0])
    labels = make_segment_labels_from_gt(gt_s, gt_e, seg_s, window_sec=2.0)
    assert labels[0]  # segment [0, 2] fully contains [1, 1.5]
    assert labels[1]  # segment [1, 3] fully contains [1, 1.5]
    assert not labels[2]  # segment [2, 4] does not fully contain [1, 1.5]


def test_compute_fixed_window_curves_basic():
    gt_s = np.array([0.0])
    gt_e = np.array([1.0])
    df = _make_df(n=10, base_score=0.8)
    prec, rec, fp_h = compute_fixed_window_curves(
        gt_s, gt_e, df, total_hours=1.0, n_thresholds=10,
    )
    assert len(prec) == 10
    assert len(rec) == 10
    assert len(fp_h) == 10

