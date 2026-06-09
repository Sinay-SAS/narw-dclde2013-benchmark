"""Tests for DCLDE 2015 overlap-based scoring."""

import numpy as np
import pytest

from narw_benchmark.scoring.dclde2015 import (
    dclde2015_score,
    intervals_overlap,
    merge_overlapping_intervals,
    overlap_amount,
)


def test_intervals_overlap_inclusive():
    assert intervals_overlap(0.0, 2.0, 1.0, 3.0)
    assert intervals_overlap(1.0, 3.0, 0.0, 2.0)
    assert not intervals_overlap(0.0, 1.0, 2.0, 3.0)


def test_merge_overlapping_intervals():
    intervals = np.array([[0, 2], [1, 3], [5, 7]])
    merged = merge_overlapping_intervals(intervals)
    assert merged.shape == (2, 2)
    assert merged[0, 0] == 0.0
    assert merged[0, 1] == 3.0
    assert merged[1, 0] == 5.0


def test_overlap_amount():
    regions = np.array([[0, 5], [3, 8]])
    assert overlap_amount(2, 6, regions) == 4.0


def test_dclde2015_perfect_detection():
    gt_s = np.array([0.0, 10.0])
    gt_e = np.array([2.0, 12.0])
    det_s = np.array([0.0, 10.0])
    det_e = np.array([2.0, 12.0])
    res = dclde2015_score(gt_s, gt_e, det_s, det_e)
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["N_gt"] == 2
    assert res["N_det"] == 2


def test_dclde2015_false_positive():
    gt_s = np.array([0.0])
    gt_e = np.array([2.0])
    det_s = np.array([5.0])
    det_e = np.array([7.0])
    res = dclde2015_score(gt_s, gt_e, det_s, det_e)
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["falsePosI"].sum() == 1


def test_dclde2015_empty_detections():
    gt_s = np.array([0.0])
    gt_e = np.array([2.0])
    det_s = np.array([])
    det_e = np.array([])
    res = dclde2015_score(gt_s, gt_e, det_s, det_e)
    assert res["recall"] == 0.0
    assert res["N_det"] == 0


def test_dclde2015_length_mismatch_raises():
    with pytest.raises(ValueError):
        dclde2015_score(np.array([0.0]), np.array([1.0, 2.0]), np.array([]), np.array([]))
