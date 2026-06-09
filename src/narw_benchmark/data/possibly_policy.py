"""Possibly_Detected annotation handling policies."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path

import numpy as np

from narw_benchmark.data.annotations import load_ground_truth_from_csv


class PossiblyPolicy(str, Enum):
    """How to treat ``Possibly_Detected`` RIWH annotations during evaluation."""

    DEFAULT = "default"
    MASK = "mask"
    INCLUDE = "include"
    STRICT = "strict"


def parse_possibly_policy(
    *,
    include_possibly: bool = False,
    mask_possibly: bool = False,
    strict_possibly: bool = False,
) -> PossiblyPolicy:
    """Resolve mutually exclusive CLI flags to a single policy."""
    flags = int(include_possibly) + int(mask_possibly) + int(strict_possibly)
    if flags > 1:
        raise ValueError(
            "At most one of --include-possibly, --mask-possibly, "
            "--strict-possibly may be set."
        )
    if include_possibly:
        return PossiblyPolicy.INCLUDE
    if mask_possibly:
        return PossiblyPolicy.MASK
    if strict_possibly:
        return PossiblyPolicy.STRICT
    return PossiblyPolicy.DEFAULT


def add_possibly_policy_args(parser: argparse.ArgumentParser) -> None:
    """Register the three Possibly_Detected policy flags on an ArgumentParser."""
    parser.add_argument(
        "--include-possibly", action="store_true",
        help="Add Possibly_Detected intervals to ground truth (lenient).",
    )
    parser.add_argument(
        "--mask-possibly", action="store_true",
        help="Discard inference windows overlapping Possibly_Detected (headline).",
    )
    parser.add_argument(
        "--strict-possibly", action="store_true",
        help="Treat Possibly_Detected zones as negatives (penalize overlapping detections).",
    )


def possibly_policy_from_args(args: argparse.Namespace) -> PossiblyPolicy:
    return parse_possibly_policy(
        include_possibly=args.include_possibly,
        mask_possibly=args.mask_possibly,
        strict_possibly=args.strict_possibly,
    )


def load_possibly_intervals(
    gt_csv: Path,
    db_start_sec: float,
    db_end_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Load RIWH Possibly_Detected intervals clipped to the DB time span."""
    poss_s, poss_e = load_ground_truth_from_csv(
        gt_csv, species="RIWH", confidences=("Possibly_Detected",),
    )
    mask = (poss_s < db_end_sec) & (poss_e > db_start_sec)
    return poss_s[mask], poss_e[mask]


def policy_label(policy: PossiblyPolicy) -> str:
    return {
        PossiblyPolicy.DEFAULT: "default (Detected GT only)",
        PossiblyPolicy.MASK: "mask",
        PossiblyPolicy.INCLUDE: "include",
        PossiblyPolicy.STRICT: "strict",
    }[policy]
