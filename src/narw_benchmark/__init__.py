"""
NARW DCLDE 2013 benchmark evaluation pipeline.

Reproducible overlap-based scoring (DCLDE 2015), fixed-window and
variable-length curves, and figure generation for North Atlantic right whale
upcall detectors.
"""

from narw_benchmark.scoring.dclde2015 import (
    dclde2015_score,
    intervals_overlap,
    merge_overlapping_intervals,
    overlap_amount,
)
from narw_benchmark.scoring.curves import (
    apply_moving_average,
    apply_nms_1d,
    build_discard_mask_for_segments,
    compute_variable_length_curves,
    compute_segment_roc_from_gt,
    compute_fixed_window_curves,
    form_variable_length_detections,
    make_segment_labels_from_gt,
    segments_to_intervals_sec,
)
from narw_benchmark.data.db import (
    create_inference_db,
    insert_inference_rows,
)

__version__ = "0.1.0"

__all__ = [
    "dclde2015_score",
    "merge_overlapping_intervals",
    "overlap_amount",
    "intervals_overlap",
    "segments_to_intervals_sec",
    "apply_nms_1d",
    "apply_moving_average",
    "form_variable_length_detections",
    "compute_fixed_window_curves",
    "compute_variable_length_curves",
    "make_segment_labels_from_gt",
    "compute_segment_roc_from_gt",
    "build_discard_mask_for_segments",
    "create_inference_db",
    "insert_inference_rows",
]
