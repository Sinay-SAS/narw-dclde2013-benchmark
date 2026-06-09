"""Tests for Possibly_Detected handling policies."""

import numpy as np
import pandas as pd
import pytest

from narw_benchmark.data.possibly_policy import PossiblyPolicy, parse_possibly_policy
from narw_benchmark.scoring.curves import intervals_overlap_zones
from narw_benchmark.scoring.dclde2015 import dclde2015_score, mark_fp_overlapping_zones


def test_parse_possibly_policy_mutually_exclusive():
    with pytest.raises(ValueError, match="At most one"):
        parse_possibly_policy(include_possibly=True, mask_possibly=True)
    with pytest.raises(ValueError, match="At most one"):
        parse_possibly_policy(mask_possibly=True, strict_possibly=True)


def test_parse_possibly_policy_values():
    assert parse_possibly_policy() == PossiblyPolicy.DEFAULT
    assert parse_possibly_policy(mask_possibly=True) == PossiblyPolicy.MASK
    assert parse_possibly_policy(include_possibly=True) == PossiblyPolicy.INCLUDE
    assert parse_possibly_policy(strict_possibly=True) == PossiblyPolicy.STRICT


def test_mark_fp_overlapping_zones_forces_fp_on_ambiguous_overlap():
    gt_s = np.array([0.0])
    gt_e = np.array([1.0])
    det_s = np.array([0.5])
    det_e = np.array([2.5])
    res = dclde2015_score(gt_s, gt_e, det_s, det_e)
    assert not res["falsePosI"][0]

    poss_s = np.array([0.0])
    poss_e = np.array([2.0])
    forced = mark_fp_overlapping_zones(det_s, det_e, res["falsePosI"], poss_s, poss_e)
    assert forced[0]


def test_intervals_overlap_zones_segments():
    starts = np.array([0.0, 5.0])
    ends = np.array([2.0, 7.0])
    zones_s = np.array([4.0])
    zones_e = np.array([6.0])
    mask = intervals_overlap_zones(starts, ends, zones_s, zones_e)
    assert mask.tolist() == [False, True]


def test_build_discard_mask_excludes_overlapping_segments():
    from narw_benchmark.scoring.curves import build_discard_mask_for_segments

    dates = pd.date_range("2009-04-01", periods=5, freq="2s")
    poss_s = np.array([dates[1].timestamp()])
    poss_e = np.array([dates[2].timestamp() + 1.0])
    discard = build_discard_mask_for_segments(dates, poss_s, poss_e, window_sec=2.0)
    assert discard.any()
    assert not discard.all()
